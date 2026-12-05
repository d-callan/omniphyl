#!/usr/bin/env python3
"""Sequence-based contaminant screen for OmniPhyl pilot fragments.

Two layers (no external dependencies — pure Python + stdlib):

  1. Ambiguity gate: fragments with >MAX_AMB_FRAC non-ACGT bases are rejected.
     (Already applied in fetch_refseq_corpus.py at 5%; this step re-checks and
     allows tuning independently of the fetch step.)

  2. Known-contaminant screen: reject fragments with containment > MAX_CONT_HIT
     in any of: human GRCh38 (Alu/repeat source), phiX174 (sequencing spike-in),
     UniVec core (vector/adapter).  Sketches are built on first run and cached.
     The human sketch is subsampled 1/SKETCH_MOD (~1 GB of int 21-mers for
     the full genome; full density would need hundreds of GB); use
     --human-fasta to point at a local GRCh38 FASTA, or omit to skip this layer.
     The human screen is clade-aware: chordate fragments (phylum Chordata,
     or the vertebrate_* RefSeq groups when the rank columns are empty)
     are exempt — shared vertebrate genes would otherwise false-reject
     legitimate corpus members.  UniVec/phiX apply to every clade.
     Accessions that are themselves a contaminant species (most fragments hit)
     are exempted rather than deleted — see --contam-acc-frac.

NOTE: this screen cannot see contamination *inside* deposited assemblies — a
foreign contig in a deposit is self-consistent with it and matches none of
the lab-contaminant sketches.  Catching deposit contamination needs a
taxonomic-concordance check, which is a different tool.

Outputs in --outdir:
  fragments_screened.fna     passing fragments
  labels_screened.tsv        labels for passing fragments
  fragments_rejected.tsv     rejected fragment IDs + reason + containment scores

Usage:
  python screen_contaminants.py \\
      --fragments data/pilot/fragments.fna \\
      --labels    data/pilot/labels.tsv \\
      --outdir    data/pilot
"""
import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import sys
import urllib.request
from pathlib import Path

# Known contaminant URLs (small; fetched automatically if not cached)
PHIX_URL = ("https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/819/615/"
            "GCF_000819615.1_ViralProj14015/"
            "GCF_000819615.1_ViralProj14015_genomic.fna.gz")
UNIVEC_URL = "https://ftp.ncbi.nlm.nih.gov/pub/UniVec/UniVec_Core"

KMER_K = 21
MAX_AMB_FRAC = 0.05
MAX_CONT_HIT = 0.10
# An accession whose contaminant-hit fraction exceeds this is itself a
# contaminant-species member (e.g. phiX174 deliberately sampled as a viral
# genome — UniVec contains phiX sequence, so all its fragments "hit").
# Its fragments are kept: rejecting them would silently delete a legitimate
# corpus member rather than contamination.  0.5 is the natural split between
# "assembly mostly contaminant" and "isolated contamination island"; a tie
# is treated as contamination (conservative).
CONTAM_ACC_FRAC = 0.5


# ---------------------------------------------------------------------------
# k-mer utilities
# ---------------------------------------------------------------------------

# Canonical k-mers are stored as 2-bit ints (A=0,C=1,G=2,T=3).  For
# equal-length k-mers this ordering matches the string ordering, so
# min(fwd, revcomp) selects the same canonical representative while
# costing ~8 bytes per entry instead of ~70 for a Python str.
#
# A multi-Gb reference still cannot be sketched at full density: GRCh38
# has O(10^9) unique canonical 21-mers -- hundreds of GB even packed.
# The human sketch is therefore subsampled 1/SKETCH_MOD by a
# deterministic hash predicate, and containment() applies the SAME
# predicate to the query side: a fragment fully inside the reference
# still scores ~1.0, since every sampled query k-mer is also a sampled
# reference k-mer.  Small references (phiX174, UniVec) keep mod=1
# (full density) -- sampling them would only cost sensitivity.
SKETCH_MOD = 64
# Knuth multiplicative constant -- deterministic across processes/runs
# (builtin hash() is salt-randomized), so cached sketches stay valid.
_HASH_MUL = 6364136223846793005
_BASE2BIT = {"A": 0, "C": 1, "G": 2, "T": 3}


def _keep(w: int, mod: int) -> bool:
    return mod == 1 or (w * _HASH_MUL) % mod == 0


def kmers(seq: str, k: int = KMER_K, mod: int = 1) -> set[int]:
    """Canonical k-mers of an uppercased sequence as 2-bit ints; when
    mod > 1, keep only those passing the sampling predicate.

    Rolling encoding: fwd packs the last k bases (earliest base most
    significant); rc packs their complements with the newest base most
    significant -- i.e. the revcomp of the trailing window.  The run
    resets on any non-ACGT character.
    """
    mask = (1 << (2 * k)) - 1
    hi = 2 * (k - 1)
    fwd = rc = run = 0
    out: set[int] = set()
    for ch in seq:
        b = _BASE2BIT.get(ch)
        if b is None:
            fwd = rc = run = 0
            continue
        run += 1
        fwd = ((fwd << 2) | b) & mask
        rc = (rc >> 2) | ((3 - b) << hi)
        if run >= k:
            w = fwd if fwd <= rc else rc
            if _keep(w, mod):
                out.add(w)
    return out


def containment(query_kmers: set[int], ref_kmers: set[int],
                mod: int = 1) -> float:
    """Jaccard containment |q n ref| / |q|; the query side is filtered
    by the same sampling predicate used to build a mod-subsampled
    reference sketch, so the estimate is preserved for contained
    queries.  mod=1 compares full sets."""
    n = hits = 0
    for w in query_kmers:
        if not _keep(w, mod):
            continue
        n += 1
        if w in ref_kmers:
            hits += 1
    return hits / n if n else 0.0


# ---------------------------------------------------------------------------
# FASTA I/O
# ---------------------------------------------------------------------------

def iter_fasta(path: Path):
    """Yield (header_line, sequence) from plain or gzipped FASTA."""
    opener = gzip.open if str(path).endswith(".gz") else open
    name, chunks = None, []
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name = line[1:]
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        yield name, "".join(chunks)


def iter_fasta_index(path: Path) -> dict[str, int]:
    """Return dict of frag_id -> byte offset in a plain (non-gzipped) FASTA."""
    offsets = {}
    with open(path, "rb") as f:
        pos = f.tell()
        line = f.readline()
        while line:
            if line.startswith(b">"):
                fid = line[1:].strip().decode()
                offsets[fid] = pos
            pos = f.tell()
            line = f.readline()
    return offsets


def _read_seq_at(fh, offset: int) -> str:
    fh.seek(offset)
    fh.readline()  # skip header
    chunks = []
    for line in fh:
        if line.startswith(b">"):
            break
        chunks.append(line.strip())
    return b"".join(chunks).decode("ascii").upper()


def read_seq_at(path: Path, offset: int) -> str:
    with open(path, "rb") as f:
        return _read_seq_at(f, offset)


# ---------------------------------------------------------------------------
# Assembly sketch building
# ---------------------------------------------------------------------------

def sketch_fasta(fasta_path: Path, mod: int = 1) -> set[int]:
    """Build a k-mer sketch (canonical 21-mer ints) from a FASTA file."""
    sketch: set[int] = set()
    for _, seq in iter_fasta(fasta_path):
        sketch |= kmers(seq.upper(), mod=mod)
    return sketch


def load_or_build_sketch(fasta_path: Path, cache_dir: Path,
                         mod: int = 1) -> set[int]:
    """Build + cache assembly sketch as newline-separated k-mer ints.

    The `sketch2_` filename version-bumps the cache format: earlier runs
    cached string k-mers, which must not be read as int sketches.
    """
    key = hashlib.md5(str(fasta_path).encode()).hexdigest()[:12]
    cache = cache_dir / f"sketch2_{key}_m{mod}.txt"
    if cache.exists():
        return {int(x) for x in cache.read_text().split()}
    print(f"  building sketch for {fasta_path.name} (mod={mod}) ...",
          file=sys.stderr)
    sk = sketch_fasta(fasta_path, mod)
    cache.write_text("\n".join(str(x) for x in sorted(sk)))
    return sk


# ---------------------------------------------------------------------------
# Known contaminant fetch + sketch
# ---------------------------------------------------------------------------

def _fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    print(f"  fetching {url} ...", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return dest


def load_contaminant_sketches(
        cache_dir: Path,
        human_fasta: Path | None) -> dict[str, tuple[set[int], int]]:
    """Return {name: (kmer_set, sketch_mod)} per contaminant source."""
    sketches: dict[str, tuple[set[int], int]] = {}

    # phiX174
    phix = _fetch(PHIX_URL, cache_dir / "phiX174_genomic.fna.gz")
    sketches["phiX174"] = (load_or_build_sketch(phix, cache_dir), 1)

    # UniVec_Core (plain FASTA, no gz)
    uv = _fetch(UNIVEC_URL, cache_dir / "UniVec_Core.fna")
    sketches["UniVec_Core"] = (load_or_build_sketch(uv, cache_dir), 1)

    # Human (optional — subsampled; see SKETCH_MOD)
    if human_fasta is not None:
        if not human_fasta.exists():
            print(f"WARNING: --human-fasta {human_fasta} not found; "
                  f"skipping human screen", file=sys.stderr)
        else:
            sketches["human_GRCh38"] = (
                load_or_build_sketch(human_fasta, cache_dir,
                                     mod=SKETCH_MOD), SKETCH_MOD)

    return sketches


# ---------------------------------------------------------------------------
# Clade gating for the human screen
# ---------------------------------------------------------------------------

# RefSeq groups that are entirely chordate -- used only when the rank
# columns in labels.tsv are empty (unresolved taxonomy).
_CHORDATE_GROUPS = {"vertebrate_mammalian", "vertebrate_other"}


def is_chordate(meta: dict) -> bool:
    """True when the fragment's labelled lineage is Chordata: the
    GRCh38 containment screen must not reject genuine vertebrate
    sequence — conserved protein-coding k-mers legitimately share
    21-mers with human."""
    if meta.get("phylum"):
        return meta["phylum"] == "Chordata"
    return meta.get("group") in _CHORDATE_GROUPS


# ---------------------------------------------------------------------------
# Parallel fragment screen
# ---------------------------------------------------------------------------
# Populated in main() BEFORE the fork pool starts; workers inherit these
# copy-on-write.  The big contaminant sketches are read-only, so forking
# avoids both pickling them and duplicating their pages.
_FRAG_PATH = None
_OFFSETS: dict[str, int] = {}
_LABELS: dict[str, dict] = {}
_CONT: dict[str, tuple[set[int], int]] = {}
_MAX_AMB = MAX_AMB_FRAC
_MAX_HIT = MAX_CONT_HIT


def _screen_chunk(fids: list[str]) -> tuple[list, list]:
    """Screen a chunk of frag_ids -> (rejected_rows, contam_hits)."""
    out_rej: list = []
    out_hits: list = []
    with open(_FRAG_PATH, "rb") as fh:
        for fid in fids:
            meta = _LABELS[fid]
            seq = _read_seq_at(fh, _OFFSETS[fid])
            # Layer 1: ambiguity gate
            amb = (sum(1 for c in seq if c not in "ACGT")
                   / max(len(seq), 1))
            if amb > _MAX_AMB:
                out_rej.append({"frag_id": fid,
                                "reason": "high_ambiguity",
                                "detail": f"amb_frac={amb:.3f}"})
                continue
            if not _CONT:
                continue
            # Layer 2: known contaminants (human sketch skipped for
            # chordate fragments -- see is_chordate)
            frag_k = kmers(seq)
            chordate = is_chordate(meta)
            hit = None
            hit_score = 0.0
            for cname, (csk, cmod) in _CONT.items():
                if cname == "human_GRCh38" and chordate:
                    continue
                sc = containment(frag_k, csk, cmod)
                if sc > _MAX_HIT and sc > hit_score:
                    hit, hit_score = cname, sc
            if hit is not None:
                out_hits.append(
                    (meta["accession"], fid, hit, hit_score))
    return out_rej, out_hits


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fragments", required=True, type=Path,
                    help="fragments.fna from fetch_refseq_corpus.py")
    ap.add_argument("--labels", required=True, type=Path,
                    help="labels.tsv from fetch_refseq_corpus.py")
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--human-fasta", type=Path, default=None,
                    help="path to local GRCh38 FASTA for human contaminant "
                         "screen (optional; layer skipped if absent)")
    ap.add_argument("--max-amb-frac", type=float, default=MAX_AMB_FRAC)
    ap.add_argument("--max-cont-hit", type=float, default=MAX_CONT_HIT,
                    help="maximum containment in any known-contaminant sketch "
                         "before rejection")
    ap.add_argument("--contam-acc-frac", type=float, default=CONTAM_ACC_FRAC,
                    help="accessions whose contaminant-hit fraction exceeds "
                         "this are contaminant-species members; their "
                         "fragments are kept (default 0.5)")
    ap.add_argument("--skip-contaminant-check", action="store_true",
                    help="skip layer 2 (known contaminants)")
    ap.add_argument("--workers", type=int,
                    default=min(32, os.cpu_count() or 1),
                    help="parallel fragment-screen workers (fork pool; "
                         "default min(32, ncpu))")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.outdir / "_screen_cache"
    cache_dir.mkdir(exist_ok=True)
    # Load labels
    labels: dict[str, dict] = {}
    with open(args.labels, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            labels[row["frag_id"]] = row
    print(f"loaded {len(labels)} fragment labels")

    # Index fragments file for random-access reads
    print("indexing fragments ...")
    offsets = iter_fasta_index(args.fragments)

    # Load known-contaminant sketches (layer 2)
    cont_sketches: dict[str, set[str]] = {}
    if not args.skip_contaminant_check:
        print("loading known-contaminant sketches ...")
        cont_sketches = load_contaminant_sketches(cache_dir, args.human_fasta)
        print(f"  contaminant sources: {list(cont_sketches.keys())}")

    # Screen each fragment (parallel: the fork pool inherits the
    # read-only index, labels and sketches copy-on-write).
    global _FRAG_PATH, _OFFSETS, _LABELS, _CONT, _MAX_AMB, _MAX_HIT
    _FRAG_PATH, _OFFSETS, _LABELS, _CONT = (
        args.fragments, offsets, labels, cont_sketches)
    _MAX_AMB, _MAX_HIT = args.max_amb_frac, args.max_cont_hit

    rejected: list[dict] = []
    # Contaminant hits are held per accession: an accession that is itself a
    # contaminant species is exempted wholesale in the post-pass below.
    pending_contam: dict[str, list] = {}

    fids = list(labels)
    chunk_sz = max(256, len(fids) // (args.workers * 8) or 1)
    chunks = [fids[i:i + chunk_sz]
              for i in range(0, len(fids), chunk_sz)]
    if args.workers > 1 and len(chunks) > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(args.workers) as pool:
            results = pool.map(_screen_chunk, chunks)
    else:
        results = [_screen_chunk(c) for c in chunks]
    for rej, hits in results:
        rejected.extend(rej)
        for acc, fid, src, sc in hits:
            pending_contam.setdefault(acc, []).append((fid, src, sc))

    # Accessions that are themselves a contaminant species trip the
    # contaminant screen on most of their fragments (e.g. phiX174 sampled as
    # a viral genome).  Rejecting them would silently delete a legitimate
    # corpus member, so above --contam-acc-frac the accession's hits are
    # forgiven; below it, isolated hits are contamination islands and are
    # rejected.
    contam_members: list[str] = []
    if pending_contam:
        acc_totals: dict[str, int] = {}
        for meta in labels.values():
            a = meta["accession"]
            acc_totals[a] = acc_totals.get(a, 0) + 1
        for acc, hits in pending_contam.items():
            if len(hits) / acc_totals[acc] > args.contam_acc_frac:
                contam_members.append(acc)
            else:
                rejected.extend(
                    {"frag_id": fid, "reason": "contaminant_hit",
                     "detail": f"source={src} containment={sc:.3f}"}
                    for fid, src, sc in hits)
        if contam_members:
            print(f"  contaminant-species members exempted: "
                  f"{sorted(contam_members)}")

    rejected_ids = {r["frag_id"] for r in rejected}
    pass_ids = [fid for fid in labels if fid not in rejected_ids]

    print(f"passed: {len(pass_ids)}  rejected: {len(rejected)}")

    # Emit passing fragments FASTA
    out_fna = args.outdir / "fragments_screened.fna"
    pass_set = set(pass_ids)
    with open(out_fna, "w") as ff, open(args.fragments, "rb") as fh:
        for fid in pass_ids:  # pass_set kept for label filtering below
            seq = _read_seq_at(fh, offsets[fid])
            ff.write(f">{fid}\n")
            for i in range(0, len(seq), 70):
                ff.write(seq[i:i + 70] + "\n")
    print(f"wrote {out_fna}")

    # Emit passing labels TSV
    out_lab = args.outdir / "labels_screened.tsv"
    with open(args.labels, newline="") as src, \
         open(out_lab, "w", newline="") as dst:
        reader = csv.DictReader(src, delimiter="\t")
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames,
                                delimiter="\t")
        writer.writeheader()
        for row in reader:
            if row["frag_id"] in pass_set:
                writer.writerow(row)
    print(f"wrote {out_lab}")

    # Emit rejection log
    out_rej = args.outdir / "fragments_rejected.tsv"
    with open(out_rej, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frag_id", "reason", "detail"],
                           delimiter="\t")
        w.writeheader()
        w.writerows(rejected)
    print(f"wrote {out_rej}")

    # Summary stats by reason
    reasons: dict[str, int] = {}
    for r in rejected:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    manifest = {
        "n_input": len(labels),
        "n_passed": len(pass_ids),
        "n_rejected": len(rejected),
        "rejection_reasons": reasons,
        "contaminant_member_accessions": sorted(contam_members),
        "n_exempt_member_frags": sum(len(pending_contam[a])
                                     for a in contam_members),
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    (args.outdir / "screen_manifest.json").write_text(
        json.dumps(manifest, indent=2))
    print("rejection breakdown:", reasons)


if __name__ == "__main__":
    main()
