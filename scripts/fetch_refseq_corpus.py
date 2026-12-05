#!/usr/bin/env python3
"""Fetch RefSeq genomes and slice simulated fragments (OmniPhyl pilot corpus).

Zero-dependency (stdlib only). Steps:
  1. Download per-group assembly summaries from NCBI RefSeq FTP.
  2. Filter to latest, full-representation assemblies with GFF annotation
     (HTTP HEAD check; assemblies without GFF are dropped and logged).
  3. Sample one assembly per phylum per group (--one-per-rank phylum)
     to maximise phylogenetic diversity without flat-count bias.
  4. Download genomic FASTA + GFF, slice fragments by nucleotide budget
     (--nt-budget bytes per assembly, size-normalised across genomes).
  5. Label each fragment: taxonomy ranks via new_taxdump rankedlineage.dmp
     + CDS annotation via GFF3 interval intersection, emitted as
     composition fractions (coding_frac in [0,1]) — mixture-aware labels
     so mixed windows keep their boundary signal (see
     docs/annotation-cascade.md label-schema note). `coding` binary
     (>=50% overlap) retained for backward compatibility.
  6. With --veupath, prefer VEuPathDB gene models where available: the
     UCSC GenArk contrib track `VEuPathDBGeneModels` (~440 assemblies,
     VEuPathDB release 68) is pulled via the UCSC JSON API and seqids are
     bridged with the hub's chromAlias.txt. Per-assembly fallback to
     RefSeq GFF. `label_source` records which tier produced each row.

Outputs in --outdir:
  genomes/<accession>.fna.gz     transient: deleted after slicing
  genomes/<accession>.gff.gz     transient: deleted after slicing
  fragments.fna                  simulated fragments
  labels.tsv                     frag_id, accession, seqid, start, end,
                                 length, taxid, group, coding,
                                 label_source,
                                 coding_frac, boundary, n_boundaries,
                                 boundary_offset,
                                 domain, phylum, class, order, family,
                                 genus, species
  skipped.tsv                    accessions dropped + reason
  manifest.json                  provenance (args, counts, timestamp)

Label column semantics (NA when the seqid has no GFF coverage):
  coding_frac      fraction of fragment overlapped by CDS intervals
  boundary         1 if 0 < coding_frac < 1 (window contains a CDS edge
                   or partial coverage), else 0 — the candidacy label
  n_boundaries     unique CDS interval edges strictly inside the window
  boundary_offset  position [0,1] within the window of the CDS edge
                   nearest the window centre (offset-head target)

Usage:
  python fetch_refseq_corpus.py --outdir ../data/pilot \
      --groups archaea bacteria fungi protozoa invertebrate plant \
                vertebrate_mammalian vertebrate_other viral \
      --one-per-rank phylum \
      --frag-len-min 500 --frag-len-max 500 \
      --nt-budget 100000
"""
import argparse
import csv
import errno
import gzip
import io
import json
import os
import random
import re
import shutil
import sys
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

NCBI_BASE = {
    "refseq": "https://ftp.ncbi.nlm.nih.gov/genomes/refseq",
    "genbank": "https://ftp.ncbi.nlm.nih.gov/genomes/genbank",
}
TAXDUMP_URL = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/new_taxdump/new_taxdump.tar.gz"
# GTDB release pin: the base dir AND every filename carry the release
# tag (releases/latest floated to r232 and the un-pinned names broke).
# Bump GTDB_RELEASE together with the dir version below when updating.
GTDB_RELEASE = "r226"
GTDB_BASE = ("https://data.gtdb.ecogenomic.org/releases/"
             f"release{GTDB_RELEASE[1:]}/{GTDB_RELEASE[1:]}.0")
GTDB_FILES = {
    "archaea": f"ar53_taxonomy_{GTDB_RELEASE}.tsv.gz",
    "bacteria": f"bac120_taxonomy_{GTDB_RELEASE}.tsv.gz",
}
PFAM_HMM_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz"
UCSC_API = "https://api.genome.ucsc.edu"
UCSC_HUBS = "https://hgdownload.soe.ucsc.edu/hubs"
VEUPATH_TRACK = "VEuPathDBGeneModels"  # UCSC GenArk contrib track (~440 assemblies, release 68)

GROUPS = ["archaea", "bacteria", "fungi", "invertebrate", "plant",
          "protozoa", "vertebrate_mammalian", "vertebrate_other", "viral"]

RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]

# Within a rank group, picks prefer more complete assemblies; Scaffold
# (and Contig) members only fill slots after better levels exhaust —
# completeness is nice-to-have for fragment slicing, not a hard gate.
LEVEL_PREF = {"Complete Genome": 0, "Chromosome": 1,
              "Scaffold": 2, "Contig": 3}

# --offline-cache mode: download() refuses any network fetch and
# genomes resolve from the prefetched raw_genomes/{acc:0:7}/ layout
# (set in main() from --offline-cache; gg compute-node mode).
OFFLINE = False
OFFLINE_CACHE: Path | None = None
# rankedlineage.dmp column order (after taxid, name):
RL_COLS = ["species", "genus", "family", "order", "class", "phylum",
           "kingdom", "superkingdom"]


def download(url: str, dest: Path, retries: int = 3, timeout: int = 300,
             max_secs: int = 1800) -> Path:
    """url -> dest, resumable-naive.

    `timeout` is a per-read socket timeout; `max_secs` is a wall-clock cap
    on the whole transfer. NCBI FTP sometimes trickles at KB/s without
    ever stalling, which would otherwise hold a worker hostage for hours
    on a multi-GB assembly.
    """
    if OFFLINE:
        raise FileNotFoundError(
            f"--offline-cache miss: {url} -> {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        part = dest.parent / (dest.name + ".part")
        try:
            deadline = time.time() + max_secs
            # some CDNs 403 the default Python-urllib UA outright (WAF
            # bot rules; observed on ictv.global) -- send a descriptive UA
            req = urllib.request.Request(
                url, headers={"User-Agent": "omniphyl-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r, \
                    open(part, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    if time.time() > deadline:
                        err = TimeoutError(
                            f"download exceeded {max_secs}s: {url}")
                        # marker: the except below re-raises instead of
                        # retrying. A transfer that can't finish inside
                        # max_secs won't fit a second attempt either, and
                        # on a 12h Kaggle budget each retry is another
                        # 30min the worker can't spend elsewhere.
                        err.wall_clock = True
                        raise err
                    f.write(chunk)
            part.replace(dest)  # atomic: never leave a truncated cache
            return dest
        except Exception as e:
            part.unlink(missing_ok=True)  # don't leak partial downloads
            # a full disk, HTTP 404, or our own wall-clock timeout can't
            # be fixed by retrying; fail fast
            if (getattr(e, "wall_clock", False)
                    or getattr(e, "errno", None) == errno.ENOSPC
                    or getattr(e, "code", None) == 404):
                raise
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt * 5
            print(f"  retry {attempt+1} for {url} ({e}); wait {wait}s",
                  file=sys.stderr)
            time.sleep(wait)
    return dest


def load_summary(group: str, cache: Path,
                 source: str = "refseq") -> list[dict]:
    """Download + parse assembly_summary.txt for one group.

    source selects the RefSeq or GenBank FTP tree (identical file
    format; GenBank rows carry gbrs_paired_asm pointing at any RefSeq
    twin, which main() uses to keep only genuinely new assemblies).
    """
    p = cache / f"assembly_summary_{source}_{group}.txt"
    if not p.exists():
        download(f"{NCBI_BASE[source]}/{group}/assembly_summary.txt", p)
    rows = []
    with open(p, encoding="utf-8", errors="replace") as f:
        header = None
        for line in f:
            if not line.startswith("#"):
                break
            h = line.lstrip("# ")
            if h.startswith("assembly_accession"):
                header = h.rstrip("\n").split("\t")
        reader = csv.DictReader(f, fieldnames=header, delimiter="\t")
        for row in reader:
            row["group"] = group
            rows.append(row)
    return rows


def has_gff(row: dict, timeout: int = 10) -> bool:
    """HEAD-check whether the GFF file exists on the FTP mirror."""
    ftp_dir = row["ftp_path"].replace("ftp://", "https://").rstrip("/")
    name = ftp_dir.rsplit("/", 1)[-1]
    url = f"{ftp_dir}/{name}_genomic.gff.gz"
    for a in range(3):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=timeout):
                return True
        except Exception as e:
            if getattr(e, "code", None) == 404:
                return False
            # NCBI throttles concurrent HEAD bursts; back off and retry
            time.sleep(2 * (a + 1))
    return False


# Benign RefSeq exclusion reasons (MAGs, SAGs, environmental/uncultured
# isolates) allowed when include_mags=True, while keeping hard quality/
# contamination rejections ('contaminated', 'chimeric', 'low quality', etc.)
# blocked.
MAG_EXCLUSION_OK = (
    "derived from metagenome",
    "derived from single cell",
    "derived from environmental source",
    "uncultured",
    "genus undefined",
)


def _excl_ok(row: dict, include_mags: bool = False) -> bool:
    ex = (row.get("excluded_from_refseq") or "na").strip()
    if ex in ("", "na") or row.get("_gtdb_lin"):
        return True
    if not include_mags:
        return False
    parts = [p.strip().lower() for p in ex.split(";") if p.strip()]
    return bool(parts) and all(
        any(tag in p for tag in MAG_EXCLUSION_OK) for p in parts)


def parse_group_map(spec: str, cast=str) -> dict[str, object]:
    """Parse 'protozoa=species,fungi=species' -> {'protozoa': 'species', ...}."""
    out: dict[str, object] = {}
    for item in (spec or "").split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = cast(v.strip())
    return out


def select_assemblies(rows: list[dict], levels: set[str],
                      one_per_rank: str | None,
                      rng: random.Random,
                      skipped: list[dict],
                      workers: int,
                      tax_resolver=None,
                      cache: Path | None = None,
                      per_rank_n: int = 1,
                      require_gff: bool = True,
                      covered: set | dict | None = None,
                      covered_n: int = 0,
                      mark_unresolved: bool = True,
                      include_mags: bool = False,
                      exclude_accs: set[str] | None = None,
                      drop_unresolved: bool = False) -> list[dict]:
    """Filter to eligible assemblies, then sample.

    covered/covered_n implement gap-filling from a second source: rank
    keys already picked by a previous call (each kept row is tagged
    _rank_key) get at most covered_n picks instead of per_rank_n, so a
    GenBank pass fills only values RefSeq missed (covered_n=0) or adds
    a bounded supplement. mark_unresolved=False keeps supplementary
    picks train-only: they never get the _rank_unresolved test-only
    flag.

    require_gff gates a HEAD sweep dropping picks without a RefSeq GFF;
    with it off, picks are taken directly and GFF-missing genomes train
    with annotation labels masked (taxonomy labels unaffected).

    With one_per_rank set (e.g. 'phylum'): resolve each candidate's
    species_taxid through rankedlineage.dmp (downloaded once into cache)
    and keep up to per_rank_n assemblies per distinct rank value. N>1
    keeps rank vocab shared between train and held-out genomes, so
    generalization is measurable at every rank.    Taxa without a value
    for that rank share a single fallback group — so groups like viral
    (where most taxids lack a phylum in NCBI taxonomy) don't explode
    into thousands of singletons. Fallback picks are flagged
    _rank_unresolved: they stay in the corpus as test-only genomes
    (train_omniphyl.build_split forces them into val).
    Grouping happens BEFORE the GFF HEAD sweep so only the picks (~one
    per rank value) get checked, not every candidate (bacteria alone
    has ~75k); a failed pick walks its group for an alternate. Each
    group is ordered by assembly level so Scaffold members fill slots
    only after Complete/Chromosome members are exhausted.
    """
    exclude_accs = exclude_accs or set()
    keep = [r for r in rows
            if r.get("assembly_accession") not in exclude_accs
            and r.get("assembly_accession", "").partition(".")[0]
               not in exclude_accs
            and r.get("assembly_level") in levels
            and r.get("version_status") == "latest"
            and r.get("genome_rep") == "Full"
            and _excl_ok(r, include_mags=include_mags)
            and r.get("_gtdb_qc_ok", True)
            and r.get("ftp_path", "").startswith(("ftp://", "https://"))]
    rng.shuffle(keep)

    if one_per_rank:
        taxids = {r.get("species_taxid") for r in keep
                  if r.get("species_taxid")}
        tax_map = tax_resolver(taxids, cache) if tax_resolver else {}
        # A taxid missing the requested rank is either a GAP on an
        # otherwise-resolved lineage (protists without a phylum) or a
        # genuinely UNPLACED taxon (new virus with a species name and
        # almost nothing above it). Gaps train normally (their missing
        # label is masked) and group by the nearest resolved neighbour
        # rank for diversity; unplaced taxa (<=2 of the 6 lineage ranks
        # resolved) pool under _unresolved and are flagged test-only.
        rk_order = ["species", "genus", "family", "order", "class",
                    "phylum", "domain"]
        i_req = rk_order.index(one_per_rank) if one_per_rank in rk_order else -1
        lin_ranks = [rk for rk in rk_order[1:] if rk != "species"]
        scan_order = sorted((rk for rk in lin_ranks if rk != one_per_rank),
                            key=lambda rk: abs(rk_order.index(rk) - i_req))
        groups: dict[str, list] = defaultdict(list)
        for r in keep:
            lin = (r.get("_gtdb_lin") or r.get("_ictv_lin")
                   or tax_map.get(r.get("species_taxid", ""), {}))
            rank_val = lin.get(one_per_rank)
            if not rank_val:
                resolved = sum(1 for rk in lin_ranks if lin.get(rk))
                if resolved <= 2:
                    groups["_unresolved"].append(r)
                    continue
                near = next((lin[rk] for rk in scan_order if lin.get(rk)),
                            None)
                groups[f"_gap:{near}" if near else "_unresolved"].append(r)
                continue
            groups[rank_val].append(r)
        # prefer better assemblies within each rank value: the pre-group
        # shuffle already randomised order, so a stable sort by level
        # keeps randomness inside a level while preferring completeness.
        # Within a rank group (e.g. genus), interleave distinct lower-rank
        # values (species -> strain taxid) first so per_rank_n>1 spreads
        # picks across distinct species before taking a second strain of
        # the same species.
        candidates = []
        for key, grp in groups.items():
            grp.sort(key=lambda r: LEVEL_PREF.get(
                r.get("assembly_level", ""), 9))
            if per_rank_n > 1 and one_per_rank != "species":
                by_sub: dict[str, list] = defaultdict(list)
                for r in grp:
                    lin = (r.get("_gtdb_lin")
                           or tax_map.get(r.get("species_taxid", ""), {}))
                    sub = (lin.get("species")
                           or r.get("species_taxid")
                           or r.get("taxid")
                           or r["assembly_accession"])
                    by_sub[sub].append(r)
                interleaved: list[dict] = []
                idx = 0
                subs = list(by_sub.values())
                while True:
                    progressed = False
                    for bucket in subs:
                        if idx < len(bucket):
                            interleaved.append(bucket[idx])
                            progressed = True
                    if not progressed:
                        break
                    idx += 1
                grp = interleaved
            candidates.append((key, grp))
    else:
        candidates = [(None, [r]) for r in keep]

    if drop_unresolved:
        # keep only rank-resolved picks: _unresolved and _gap:* rows
        # lack a real value for the selection rank (tol-v1 pass 1)
        candidates = [(k, g) for k, g in candidates
                      if k != "_unresolved"
                      and not str(k).startswith("_gap:")]

    covered = covered or {}

    def quota(key):
        if isinstance(covered, dict):
            c = covered.get(key, 0)
            return (max(0, per_rank_n - c) + covered_n
                    if c > 0 else per_rank_n)
        return covered_n if key in covered else per_rank_n

    def members_with_gff(grp, q):
        # up to q GFF-available members, scanning a couple of
        # alternates so dead FTP dirs don't starve the rank value
        got = []
        for r in grp[:q + 2]:
            if has_gff(r):
                got.append(r)
                if len(got) == q:
                    break
        return got

    # drop rank keys whose gap-fill quota is 0 before the GFF sweep
    candidates = [c for c in candidates if quota(c[0]) > 0]

    if require_gff:
        # GFF HEAD checks in parallel over picks (or all rows ungrouped)
        print(f"  checking GFF availability for {len(candidates)} picks ...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            picks = list(ex.map(lambda c: members_with_gff(c[1],
                                                         quota(c[0])),
                                candidates))
    else:
        picks = [grp[:quota(key)] for key, grp in candidates]
    keep = []
    for (key, grp), got in zip(candidates, picks):
        if not got:
            skipped.append({"accession": grp[0]["assembly_accession"],
                            "group": grp[0]["group"], "reason": "no_gff"})
            continue
        for r in got:
            r["_rank_key"] = key
        if key == "_unresolved" and mark_unresolved:
            for r in got:
                r["_rank_unresolved"] = "1"
        keep.extend(got)

    return keep


def fetch_fasta_and_gff(row: dict, dest_dir: Path,
                        require_gff: bool = True):
    ftp_dir = row["ftp_path"].replace("ftp://", "https://").rstrip("/")
    name = ftp_dir.rsplit("/", 1)[-1]
    acc = row["assembly_accession"]
    if OFFLINE_CACHE is not None:
        raw = OFFLINE_CACHE / "raw_genomes" / acc[:7]
        fna, gff = raw / f"{acc}.fna.gz", raw / f"{acc}.gff.gz"
        if not fna.exists():
            raise FileNotFoundError(f"prefetch missing {fna}")
        if not gff.exists():
            if require_gff:
                raise FileNotFoundError(f"prefetch missing {gff}")
            gff = None
        return fna, gff
    fna = dest_dir / f"{acc}.fna.gz"
    gff = dest_dir / f"{acc}.gff.gz"
    if not fna.exists():
        download(f"{ftp_dir}/{name}_genomic.fna.gz", fna)
    if not gff.exists():
        try:
            download(f"{ftp_dir}/{name}_genomic.gff.gz", gff)
        except Exception:
            if require_gff:
                raise
            gff = None
    return fna, gff


def prefetch_plan(rows: list[dict], root: Path, workers: int,
                  require_gff: bool) -> int:
    """Download each plan row's _genomic.fna.gz/.gff.gz into
    root/raw_genomes/{acc[:7]}/ -- the layout --offline-cache reads.

    NCBI/EBI throttle >8-12 concurrent streams per IP, so the plan
    keeps --dl-workers small (default 10) and relies on download()'s
    retry/backoff + atomic .part rename; reruns skip existing files.
    Returns the number of accessions whose fna (or required gff)
    failed -- nonzero means the shard stage must not start.
    """
    def one(row):
        acc = row["assembly_accession"]
        ftp_dir = row["ftp_path"].replace("ftp://", "https://").rstrip("/")
        if not ftp_dir:
            return acc, "no_ftp_path"
        name = ftp_dir.rsplit("/", 1)[-1]
        d = root / "raw_genomes" / acc[:7]
        d.mkdir(parents=True, exist_ok=True)
        fna, gff = d / f"{acc}.fna.gz", d / f"{acc}.gff.gz"
        if not fna.exists():
            try:
                download(f"{ftp_dir}/{name}_genomic.fna.gz", fna)
            except Exception as e:
                return acc, f"fna_fail:{e}"
        if not gff.exists():
            # genbank picks are gff-optional by design (annotation is
            # sparse); mirror the corpus-build exemption at L~1717
            req = require_gff and row.get("_seq_source") != "genbank"
            try:
                download(f"{ftp_dir}/{name}_genomic.gff.gz", gff)
            except Exception as e:
                return acc, ("gff_fail:" if req
                             else "gff_missing:") + str(e)
        return acc, "ok"

    n_fail = n_soft = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for n, (acc, status) in enumerate(ex.map(one, rows), 1):
            if status == "ok":
                continue
            if status.startswith(("fna_fail", "no_ftp", "gff_fail")):
                n_fail += 1
            else:
                n_soft += 1
            print(f"  prefetch {acc}: {status}", file=sys.stderr)
            if n % 500 == 0:
                print(f"  prefetch progress: {n}/{len(rows)} "
                      f"({n_fail} fail, {n_soft} soft)")
    return n_fail


def load_gff_cds(gff_path: Path) -> dict[str, list[tuple[int, int]]]:
    """seqid -> sorted list of (start, end) 0-based half-open CDS intervals."""
    cds: dict[str, list] = defaultdict(list)
    opener = gzip.open if str(gff_path).endswith(".gz") else open
    with opener(gff_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "CDS":
                continue
            seqid = parts[0]
            # GFF3 coords are 1-based inclusive; convert to 0-based half-open
            start = int(parts[3]) - 1
            end = int(parts[4])
            cds[seqid].append((start, end))
    for intervals in cds.values():
        intervals.sort()
    return cds


# --- rich GFF features (P3/E3-E5) ---------------------------------------
# Single-pass parse retaining CDS strand/phase/Parent/Dbxref so windows
# can be labelled with region composition, active reading frame,
# structural-transition flags (start/stop/splice sites) and Pfam/InterPro
# domains. All intervals are 0-based half-open.

FEAT_TYPES = {"CDS": "cds", "exon": "exon",
              "mRNA": "mrna", "transcript": "mrna",
              "rRNA": "rna", "tRNA": "rna"}
DOMAIN_RE = re.compile(
    r"(?:InterPro:IPR\d+|(?:PFAM|Pfam):PF\d+|CDD:\d+"
    r"|COG:COG\d+|TIGRFAM:TIGR\d+|PROSITE:PS\d+)")

# Transposable-element ORFs carry a CDS signal the model should not
# learn as host gene structure: their 'coding' head label is masked to
# NA (plan sec 2.3). Detection is deterministic -- GFF attribute text
# (product/gene/Note fields) plus a small set of canonical TE Pfam
# domains on the CDS record.
TE_ATTR_RE = re.compile(
    r"transpos|retrotranspos|reverse[-_ ]?transcript|retroelement"
    r"|insertion sequence|mobile element|integrase"
    r"|copia|gypsy|long terminal repeat", re.I)
TE_PFAM_DOMAINS = {"PF00078", "PF00665", "PF00075", "PF03732",
                   "PF01609", "PF07727"}


def load_gff_features(gff_path: Path) -> dict[str, dict]:
    """seqid -> {cds, exon, mrna, rna interval lists; cds_recs;
    intron, trans}.

    cds_recs entries are (start, end, strand, phase, parent, [domains]).
    Per-seqid ``intron`` intervals and ``trans`` transition coordinate
    lists are computed ONCE here -- they are properties of the whole
    chromosome, not of any single window, so deriving them per fragment
    would redo full-contig interval subtraction + parent-group sorting
    for every candidate window.

    ``trans`` holds (start_pos, stop_pos, donors, acceptors) per
    (parent, strand) transcript group, transcript-oriented: donors are
    the 3' edge of each internal CDS exon, acceptors the 5' edge of the
    next exon in transcript order. Grouping by ALL CDS records of a
    parent (not only window-visible ones) prevents an internal exon
    boundary from masquerading as a translation start or stop.

    ``intron`` = mRNA minus (exon ∪ CDS), UNION internal gaps between
    consecutive CDS segments of the same transcript, minus CDS. Three
    GFF shapes are covered: (a) full euk GFF with mRNA+exon+CDS;
    (b) mRNA+CDS but no exon rows (subtracting exons alone would call
    the entire mRNA, CDS included, 'intron'); (c) no mRNA/exon at all
    (prokaryotic/viral CDS-only GFFs), where the only introns are the
    rare spliced-CDS introns visible as inter-CDS gaps within a parent.
    """
    feats: dict[str, dict] = defaultdict(
        lambda: {"cds": [], "exon": [], "mrna": [], "rna": [],
                 "cds_recs": [], "te_cds": [], "gcodes": Counter()})
    opener = gzip.open if str(gff_path).endswith(".gz") else open
    with opener(gff_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] not in FEAT_TYPES:
                continue
            seqid, ftype = parts[0], FEAT_TYPES[parts[2]]
            start, end = int(parts[3]) - 1, int(parts[4])
            feats[seqid][ftype].append((start, end))
            if ftype == "cds":
                strand, phase = parts[6], parts[7]
                attrs = parts[8]
                # Parent= wins over protein_id=: split CDSs of one
                # transcript share Parent but may diverge on protein
                # ids; protein_id is the fallback for CDS-only GFFs
                # that never emit mRNA rows.
                parent, protein = "", ""
                for tok in attrs.split(";"):
                    if tok.startswith("Parent="):
                        parent = tok.split("=", 1)[1]
                    elif tok.startswith("protein_id="):
                        protein = tok.split("=", 1)[1]
                    elif tok.startswith("transl_table="):
                        # NCBI genetic-code id on each CDS record; the
                        # per-seqid majority vote below is the contig's
                        # declared code (alt-code mito/ciliate contigs)
                        try:
                            feats[seqid]["gcodes"][
                                int(tok.split("=", 1)[1])] += 1
                        except ValueError:
                            pass
                domains = DOMAIN_RE.findall(attrs)
                dom_ids = {d.rsplit(":", 1)[-1] for d in domains}
                if (TE_ATTR_RE.search(attrs)
                        or dom_ids & TE_PFAM_DOMAINS):
                    feats[seqid]["te_cds"].append((start, end))
                try:
                    phase = int(phase)
                except ValueError:
                    phase = 0
                feats[seqid]["cds_recs"].append(
                    (start, end, strand, phase,
                     parent or protein, domains))
    for f in feats.values():
        for k in ("cds", "exon", "mrna", "rna", "te_cds"):
            f[k].sort()
        _derive_transcript_features(f)
    return feats


def _derive_transcript_features(f: dict) -> None:
    """Fill f["trans"] and f["intron"] in place from cds_recs +
    mRNA/exon/CDS intervals (see load_gff_features docstring)."""
    by_parent: dict[tuple, list] = defaultdict(list)
    for s, e, strand, _phase, parent, _doms in f["cds_recs"]:
        by_parent[(parent or f"{s}-{e}-{strand}", strand)].append((s, e))
    trans: list[tuple] = []
    cds_gaps: list[tuple[int, int]] = []
    for (parent, strand), exs in by_parent.items():
        exs.sort()
        # transcript order: 5' -> 3' is ascending on +, descending on -
        te = exs if strand != "-" else exs[::-1]
        start_pos = te[0][0] if strand != "-" else te[0][1]
        stop_pos = te[-1][1] if strand != "-" else te[-1][0]
        donors = [te[i][1] if strand != "-" else te[i][0]
                  for i in range(len(te) - 1)]
        acceptors = [te[i + 1][0] if strand != "-" else te[i + 1][1]
                     for i in range(len(te) - 1)]
        trans.append((start_pos, stop_pos, donors, acceptors))
        for i in range(len(te) - 1):
            lo, hi = sorted((te[i], te[i + 1]))
            cds_gaps.append((lo[1], hi[0]))
    f["trans"] = trans
    # introns: mRNA minus (exon ∪ CDS) — subtract CDS too so a GFF with
    # mRNA rows but no exon rows doesn't label the entire transcript
    # (including coding sequence) as intron. Union the inter-CDS gaps
    # found above, then subtract CDS to be exact.
    coding_set = sorted(f["cds"] + f["exon"])
    intron = subtract_intervals(f["mrna"], coding_set)
    intron += [(gs, ge) for gs, ge in cds_gaps if ge > gs]
    intron = subtract_intervals(merge_intervals(intron), f["cds"])
    f["intron"] = intron


def overlap_bases(intervals: list[tuple[int, int]],
                  lo: int, hi: int) -> int:
    """Union-coverage of sorted intervals within [lo, hi)."""
    cov, cur = 0, lo
    for s, e in intervals:
        if e <= lo:
            continue
        if s >= hi:
            break
        s2, e2 = max(s, lo), min(e, hi)
        if e2 > cur:
            cov += e2 - max(s2, cur)
            cur = e2
    return cov


def merge_intervals(intervals: list[tuple[int, int]]):
    """Sorted union of possibly-overlapping half-open intervals."""
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def subtract_intervals(outer: list[tuple[int, int]],
                       inner: list[tuple[int, int]]):
    """outer minus merged(inner); both sorted, 0-based half-open."""
    out = []
    i, cur_inner_end = 0, -1
    merged = []
    for s, e in inner:
        if s > cur_inner_end:
            merged.append([s, e])
            cur_inner_end = e
        else:
            merged[-1][1] = cur_inner_end = max(cur_inner_end, e)
    for s, e in outer:
        cursor = s
        while i < len(merged) and merged[i][1] <= cursor:
            i += 1
        j = i
        while j < len(merged) and merged[j][0] < e:
            ms, me = merged[j]
            if ms > cursor:
                out.append((cursor, min(ms, e)))
            cursor = max(cursor, me)
            if cursor >= e:
                break
            j += 1
        if cursor < e:
            out.append((cursor, e))
    return out


def cds_frame(rec_start: int, rec_end: int, strand: str, phase: int,
              frag_start: int, frag_end: int) -> int:
    """0-5 frame index of a CDS record relative to window [fs, fe),
    aligned with aa_encode's 6 frames (0-2 forward offsets, 3-5 reverse).
    """
    if strand == "-":
        codon0 = rec_end - ((3 - phase) % 3)
        return 3 + (frag_end - codon0) % 3
    codon0 = rec_start + ((3 - phase) % 3)
    return (codon0 - frag_start) % 3


def feature_stats(feats: dict, seqid: str, frag_start: int,
                  frag_end: int):
    """Rich label tuple for a window, or None if seqid is unannotated.

    Returns dict: frac, n_bnd, boff (as coding_stats), intron, rna,
    frame (0-5 dominant frame, 6 multi, 7 non-coding), flags (4-bit
    start/stop/splice-donor/splice-acceptor mask), domains (IPR/PF ids
    on CDS overlapping the window by >=90bp).
    """
    f = feats.get(seqid)
    if f is None:
        return None
    flen = frag_end - frag_start
    frac, n_bnd, boff = coding_stats_iv(f["cds"], frag_start, frag_end)
    intron = (overlap_bases(f["intron"], frag_start, frag_end) / flen
              if f["intron"] else 0.0)
    rna = overlap_bases(f["rna"], frag_start, frag_end) / flen

    # active frame: coding coverage per 6-frame index over the CDS
    # records that clip this window. Transcript transition coordinates
    # (start/stop/donor/acceptor) were precomputed per seqid over ALL
    # CDS records of each parent -- a multi-exon CDS's true start/stop
    # is the outermost edge of the whole transcript, and splice sites
    # are between consecutive exons.
    cov = [0] * 6
    flags = 0
    domains: set[str] = set()
    for s, e, strand, phase, _parent, doms in f["cds_recs"]:
        if e <= frag_start or s >= frag_end:
            continue
        clip = min(e, frag_end) - max(s, frag_start)
        cov[cds_frame(s, e, strand, phase, frag_start, frag_end)] += clip
        if clip >= 90:
            domains.update(doms)
    coding_bases = sum(cov)
    if frac < 0.1:
        frame = 7
    else:
        top = max(range(6), key=lambda i: cov[i])
        frame = top if cov[top] >= 0.5 * coding_bases else 6

    for start_pos, stop_pos, donors, acceptors in f["trans"]:
        if frag_start < start_pos < frag_end:
            flags |= 1
        if frag_start < stop_pos < frag_end:
            flags |= 2
        for d in donors:
            if frag_start < d < frag_end:
                flags |= 4
                break
        for a in acceptors:
            if frag_start < a < frag_end:
                flags |= 8
                break
    # te_orf: >=half the window is TE-annotated CDS -- the window's
    # coding head is untrustworthy (masked to NA at emit time)
    te_frac = (overlap_bases(f["te_cds"], frag_start, frag_end) / flen
               if f.get("te_cds") else 0.0)
    return {"frac": frac, "n_bnd": n_bnd, "boff": boff,
            "intron": intron, "rna": rna, "frame": frame,
            "flags": flags, "domains": sorted(domains),
            "te_orf": frac >= 0.1 and te_frac >= 0.5}


def coding_stats(seqid: str, frag_start: int, frag_end: int,
                 cds: dict[str, list[tuple[int, int]]]):
    """Return (cds_frac, n_boundaries, boundary_offset) or None.

    cds_frac: fraction of the window covered by CDS intervals.
    n_boundaries: unique CDS edges strictly inside the window.
    boundary_offset: normalized [0,1] position of the edge nearest the
    window centre, or None when no edge is strictly inside. None is
    returned when the seqid has no coverage.
    """
    intervals = cds.get(seqid)
    if intervals is None:
        return None
    return coding_stats_iv(intervals, frag_start, frag_end)


def coding_stats_iv(intervals: list[tuple[int, int]],
                    frag_start: int, frag_end: int):
    """coding_stats over a bare interval list."""
    flen = frag_end - frag_start
    mid = frag_start + flen / 2
    overlap = 0
    # intervals are sorted by start; cursor marks the rightmost covered base
    # so overlapping entries (alt transcripts, overlapping genes) count once
    covered_until = frag_start
    edges: set[int] = set()
    for s, e in intervals:
        if e <= frag_start:
            continue
        if s >= frag_end:
            break
        s2, e2 = max(s, frag_start), min(e, frag_end)
        if e2 > covered_until:
            overlap += e2 - max(s2, covered_until)
            covered_until = e2
        if frag_start < s < frag_end:
            edges.add(s)
        if frag_start < e < frag_end:
            edges.add(e)
    frac = overlap / flen
    boff = ((min(edges, key=lambda p: abs(p - mid)) - frag_start) / flen
            if edges else None)
    return frac, len(edges), boff


# --- VEuPathDB label tier (UCSC GenArk contrib tracks) -------------------
#
# UCSC mirrors VEuPathDB gene models as `contrib/VEuPathDB/veupathGenes.bb`
# (track name VEuPathDBGeneModels, bigBed 12, VEuPathDB release 68) on
# ~440 GenArk assembly hubs. bigBed is binary, so data comes through the
# UCSC JSON API (stdlib-parseable); sequence-name bridging uses the hub's
# chromAlias.txt (VEuPathDB / GenBank / RefSeq names differ).

def hub_url(acc: str) -> str:
    """GenArk hub directory URL for an assembly accession."""
    prefix, rest = acc.split("_", 1)
    num = rest.split(".")[0]
    chunks = "/".join(num[i:i + 3] for i in range(0, len(num), 3))
    return f"{UCSC_HUBS}/{prefix}/{chunks}/{acc}"


def http_json(url: str, timeout: int = 60):
    req = urllib.request.Request(
        url, headers={"User-Agent": "omniphyl-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _collect_bed_items(data) -> list[dict]:
    """Walk nested UCSC API JSON; collect bigBed item dicts."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            if "chromStart" in x or ("chrom" in x and "chromEnd" in x):
                out.append(x)
                return
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(data)
    return out


def _ucsc_gtf_url(acc: str):
    """veupathGenes.gtf.gz URL via list/files, or None.

    Mirrors the brc-analytics GTFStep discovery pattern
    (api.genome.ucsc.edu/list/files -> urlList -> .gtf.gz filter); the
    file lives under contrib/VEuPathDB/ or genes/ depending on the hub.
    """
    try:
        data = http_json(f"{UCSC_API}/list/files?genome={acc}")
    except Exception:
        return None
    for entry in data.get("urlList", []):
        url = entry.get("url", "")
        if "veupathGenes.gtf.gz" in url:
            if not url.startswith("http"):
                url = f"https://hgdownload.soe.ucsc.edu/{url}"
            return url
    return None


def fetch_veupathdb_cds(acc: str, cache: Path):
    """{track_chrom: [(s,e),...]} from VEuPathDBGeneModels, or None.

    Two sources, in order: (a) the veupathGenes.gtf.gz file when the hub
    ships one (parsed with the same CDS-line logic as RefSeq GFF);
    (b) the bigBed track items via getData/track — CDS = blocks clipped
    to thick bounds (drops UTR). Returns None when the assembly hub has
    neither; caller falls back to RefSeq GFF.
    """
    gtf_url = _ucsc_gtf_url(acc)
    if gtf_url:
        gtf = cache / f"{acc}.veupathGenes.gtf.gz"
        try:
            if not gtf.exists():
                download(gtf_url, gtf)
            cds = load_gff_cds(gtf)
            if cds:
                return cds
        except Exception:
            pass
    p = cache / f"{acc}.veupath_genes.json"
    if p.exists():
        data = json.loads(p.read_text())
        if not data:
            return None
    else:
        try:
            tracks = http_json(f"{UCSC_API}/list/tracks?genome={acc}")
        except Exception:
            return None
        genome_tracks = tracks.get(acc, tracks)
        if VEUPATH_TRACK not in genome_tracks:
            return None
        try:
            data = http_json(
                f"{UCSC_API}/getData/track?genome={acc}"
                f";track={VEUPATH_TRACK};maxItemsOutput=1000000")
        except Exception:
            return None
        p.write_text(json.dumps(data))
    cds: dict[str, list] = defaultdict(list)
    for it in _collect_bed_items(data):
        chrom = it.get("chrom")
        ts = int(it.get("thickStart", it.get("chromStart", 0)))
        te = int(it.get("thickEnd", it.get("chromEnd", 0)))
        base = int(it.get("chromStart", 0))
        sizes = [int(x) for x in
                 str(it.get("blockSizes", "")).strip(",").split(",") if x]
        starts = [int(x) for x in
                  str(it.get("chromStarts", "")).strip(",").split(",") if x]
        for st, sz in zip(starts, sizes):
            s, e = max(base + st, ts), min(base + st + sz, te)
            if e > s:
                cds[chrom].append((s, e))
    for v in cds.values():
        v.sort()
    return dict(cds) if cds else None


def load_chrom_alias(acc: str, cache: Path) -> dict[str, frozenset]:
    """any alias -> frozenset of aliases on its chromAlias row."""
    p = cache / f"{acc}.chromAlias.txt"
    if not p.exists():
        try:
            download(f"{hub_url(acc)}/{acc}.chromAlias.txt", p)
        except Exception:
            return {}
    groups: dict[str, frozenset] = {}
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            cols = [c for c in line.rstrip("\n").split("\t") if c]
            if len(cols) < 2:
                continue
            grp = frozenset(cols)
            for a in cols:
                groups[a] = grp
    return groups


def veupath_intervals(veu: dict, alias_groups: dict, seqid: str):
    """CDS interval list for a FASTA seqid via chromAlias bridging."""
    for a in {seqid} | alias_groups.get(seqid, frozenset()):
        if a in veu:
            return veu[a]
    return None


def coding_label(seqid: str, frag_start: int, frag_end: int,
                 cds: dict[str, list[tuple[int, int]]],
                 min_overlap_frac: float = 0.5) -> str:
    """Return 'coding', 'non-coding', or 'NA' (seqid not in GFF)."""
    stats = coding_stats(seqid, frag_start, frag_end, cds)
    if stats is None:
        return "NA"
    return "coding" if stats[0] >= min_overlap_frac else "non-coding"


def iter_fasta_gz(path: Path):
    """Yield (seqid, sequence, full_header) triples from a gzipped FASTA.

    The full header is retained because it carries the replicon
    description ('plasmid pX', 'mitochondrion, complete genome') used to
    label each contig's replicon class.
    """
    name, hdr, seq = None, "", []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    yield name, "".join(seq), hdr
                hdr = line[1:]
                name = hdr.split()[0]
                seq = []
            else:
                seq.append(line)
    if name:
        yield name, "".join(seq), hdr


REPLICON_CLASSES = ["nuclear_or_chrom", "mitochondrion", "plastid",
                    "plasmid_or_viral"]


def replicon_of(header: str, group: str) -> str:
    """Classify a contig's replicon from its FASTA header + NCBI group.

    The 4-way head is intentionally coarse: plasmids and linear/circular
    viral genomes share one class because both are non-chromosomal
    replicons with mobile-Genetic-element sequence signatures, and the
    downstream consumer (per-contig genetic-code priors + contig-level
    taxonomy) only needs organelle-vs-extra-chromosomal separation.
    """
    h = header.lower()
    if "mitochondr" in h:
        return "mitochondrion"
    if "chloroplast" in h or "plastid" in h:
        return "plastid"
    if "plasmid" in h:
        return "plasmid_or_viral"
    if group == "viral":
        return "plasmid_or_viral"
    return "nuclear_or_chrom"


# rankedlineage.dmp has no 'realm' column: NCBI viral kingdoms live at
# realm rank, so viral taxids arrive with empty superkingdom/kingdom and
# eukaryotic groups can arrive with empty kingdom. Backfill DOMAIN only
# (the model's top rank) from the NCBI group so gap-bridging
# ancestor_of chains can still project phylum->domain; kingdom stays
# empty -- it is not a model rank and protist kingdoms are genuinely
# polyphyletic, so inventing one would corrupt lineages.
GROUP_DOMAIN = {"archaea": "Archaea", "bacteria": "Bacteria",
                "viral": "Viruses"}


def tax_domain_fallback(tax: dict, group: str) -> dict:
    """Return a copy of the lineage with an empty domain backfilled
    from the NCBI group (viral realm fix + euk kingdom-gap anchor)."""
    if tax.get("domain"):
        return tax
    rec = dict(tax)
    rec["domain"] = GROUP_DOMAIN.get(group, "Eukaryota")
    return rec


# uncultured/metagenome placeholder names are shared across thousands
# of unrelated MAGs / environmental isolates -- emitting them as
# species/genus labels would teach a fake class (plan sec 2.2). This
# is the audit contract verbatim (search semantics): names containing
# these terms anywhere are placeholders. Bare 'Candidatus' alone is a
# placeholder; 'Candidatus Foo' is a real named status and stays.
PLACEHOLDER_RE = re.compile(
    r"uncultured|unidentified|unclassified|metagenom|environmental"
    r"|^\s*candidatus\s*$", re.I)
# Species rank is stricter: 'Candidatus Foo' / 'Candidatus Foo sp.'
# carry only genus info (unnamed-species placeholders) and mask to '';
# named 'Candidatus Foo bar' species stay.  Mirrors
# audit_corpus.SPECIES_CANDIDATUS_RE.
SPECIES_CANDIDATUS_RE = re.compile(
    r"^candidatus\s+\S+(\s+sp\.?)?$", re.I)


def merge_taxonomy(row: dict, tax_map: dict) -> tuple[dict, str]:
    """NCBI-primary taxonomy merge -> (RANKS-keyed dict, tax_source).

    RANKS labels prefer NCBI rankedlineage -- the convention downstream
    tools (Kraken2/MetaPhlAn, clinical reporting) speak. GTDB fills
    only ranks NCBI leaves empty, so MAGs/SAGs absent from NCBI still
    emit labels while the phylum vocab stays single-convention (no
    silent Proteobacteria/Pseudomonadota fork). tax_source in
    {ncbi,gtdb,mixed,none} lets eval reconcile renamed clades.
    """
    ncbi = tax_map.get(row.get("species_taxid", ""), {}) or {}
    gtdb = row.get("_gtdb_lin") or {}
    merged = {rk: (ncbi.get(rk) or gtdb.get(rk) or "") for rk in RANKS}
    n_ncbi = sum(1 for rk in RANKS if ncbi.get(rk))
    n_gtdb = sum(1 for rk in RANKS if gtdb.get(rk) and not ncbi.get(rk))
    src = ("mixed" if n_ncbi and n_gtdb else
           "ncbi" if n_ncbi else
           "gtdb" if n_gtdb else "none")
    for rk in ("genus", "species"):
        v = merged.get(rk) or ""
        if (PLACEHOLDER_RE.search(v)
                or (rk == "species"
                    and SPECIES_CANDIDATUS_RE.match(v))):
            merged[rk] = ""
    return merged, src


def slice_fragments(seq: str, lo: int, hi: int,
                    nt_budget: int, max_amb_frac: float,
                    rng: random.Random):
    """Yield (start, end, subseq) windows up to nt_budget total nucleotides.

    Windows are sampled uniformly weighted by position across the sequence
    so every assembly contributes the same total nucleotides regardless of
    genome size (size-normalisation fix for genome-size bias).
    """
    L = len(seq)
    if L < lo:
        return
    emitted = 0
    attempts = 0
    max_attempts = (nt_budget // lo) * 4  # generous oversample budget
    while emitted < nt_budget and attempts < max_attempts:
        attempts += 1
        flen = rng.randint(lo, min(hi, L))
        s = rng.randint(0, L - flen)
        frag = seq[s:s + flen].upper()
        amb = sum(1 for c in frag if c not in "ACGT") / flen
        if amb <= max_amb_frac:
            yield s, s + flen, frag
            emitted += flen
            if emitted >= nt_budget:
                return


def resolve_taxonomy(taxids: set[str], cache: Path) -> dict:
    """taxid -> {rank: name} via new_taxdump rankedlineage.dmp."""
    tar_path = cache / "new_taxdump.tar.gz"
    if not tar_path.exists():
        print("downloading new_taxdump (~60MB)...")
        download(TAXDUMP_URL, tar_path)
    out = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        member = next(m for m in tf if m.name.endswith("rankedlineage.dmp"))
        with tf.extractfile(member) as f:
            for raw in io.TextIOWrapper(f, encoding="utf-8",
                                        errors="replace"):
                cols = [c.strip() for c in raw.split("|")]
                tid = cols[0]
                if tid not in taxids:
                    continue
                rec = {}
                for rname, val in zip(RL_COLS, cols[2:10]):
                    if rname == "superkingdom":
                        rec["domain"] = val or None
                    elif rname != "kingdom":
                        rec[rname] = val or None
                rec["species"] = rec.get("species") or cols[1]
                out[tid] = rec
    return out


GTDB_PREFIX_MAP = {
    "d": "domain", "p": "phylum", "c": "class", "o": "order",
    "f": "family", "g": "genus", "s": "species",
}


def parse_gtdb_lineage(lineage: str) -> dict[str, str]:
    """Parse GTDB 'd__Bacteria;p__...' string into {rank: name} dict."""
    rec: dict[str, str] = {}
    for tok in lineage.split(";"):
        tok = tok.strip()
        if "__" not in tok:
            continue
        k, v = tok.split("__", 1)
        rank = GTDB_PREFIX_MAP.get(k)
        if rank and v:
            rec[rank] = v
    return rec


def load_gtdb_taxonomy(cache: Path,
                       groups: set[str] | None = None) -> dict[str, dict]:
    """accession (with and without version) -> GTDB {rank: name} dict."""
    want = [g for g in ("archaea", "bacteria")
            if groups is None or g in groups]
    out: dict[str, dict] = {}
    for g in want:
        fname = GTDB_FILES[g]
        p = cache / fname
        if not p.exists():
            print(f"downloading GTDB {fname} ...")
            download(f"{GTDB_BASE}/{fname}", p)
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                acc, lin = parts[0].strip(), parts[1]
                if acc.startswith(("RS_", "GB_")):
                    acc = acc[3:]
                rec = parse_gtdb_lineage(lin)
                if rec:
                    out[acc] = rec
                    out[acc.split(".")[0]] = rec
    return out


def attach_gtdb_lineage(rows: list[dict],
                        gtdb_map: dict[str, dict],
                        gtdb_qc: dict | None = None) -> int:
    """Attach _gtdb_lin (+ _gtdb_qc_ok when metadata loaded) in place."""
    n = 0
    for r in rows:
        acc = r.get("assembly_accession", "")
        stem = acc.split(".")[0]
        lin = gtdb_map.get(acc) or gtdb_map.get(stem)
        if lin:
            r["_gtdb_lin"] = lin
            n += 1
        if gtdb_qc:
            qc = gtdb_qc.get(acc) or gtdb_qc.get(stem)
            if qc:
                comp, contam = qc
                r["_gtdb_qc_ok"] = (comp >= GTDB_MIN_COMPLETENESS
                                    and contam <= GTDB_MAX_CONTAMINATION)
    return n


GTDB_META_FILES = {
    "archaea": f"ar53_metadata_{GTDB_RELEASE}.tsv.gz",
    "bacteria": f"bac120_metadata_{GTDB_RELEASE}.tsv.gz",
}
# GenBank rows lack excluded_from_refseq entirely, so _excl_ok alone
# passes chimeric/low-quality MAGs straight into the corpus. The GTDB
# CheckM metrics are the only QC signal covering them (plan sec 2.2).
GTDB_MIN_COMPLETENESS = 80.0
GTDB_MAX_CONTAMINATION = 10.0


def load_gtdb_metadata(cache: Path,
                       groups: set[str] | None = None) -> dict[str, tuple]:
    """accession -> (checkm_completeness, checkm_contamination) from the
    release-pinned GTDB metadata TSVs."""
    want = [g for g in ("archaea", "bacteria")
            if groups is None or g in groups]
    out: dict[str, tuple] = {}
    for g in want:
        fname = GTDB_META_FILES[g]
        p = cache / fname
        if not p.exists():
            print(f"downloading GTDB metadata {fname} ...")
            download(f"{GTDB_BASE}/{fname}", p)
        with gzip.open(p, "rt", encoding="utf-8",
                       errors="replace") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                acc = row.get("accession", "")
                if acc.startswith(("RS_", "GB_")):
                    acc = acc[3:]
                try:
                    qc = (float(row["checkm_completeness"]),
                          float(row["checkm_contamination"]))
                except (TypeError, ValueError):
                    continue
                out[acc] = qc
                out[acc.split(".")[0]] = qc
    return out


# ICTV VMR fallback for viral rank bucketing: GTDB covers bacteria/
# archaea only, so viral rows without a rankedlineage value for the
# selection rank would otherwise pool under _unresolved (plan sec 2.2).
# ICTV moved MSL releases to a Drupal site: /msl/current 301s to a
# versioned .xlsx and no CSV is published. urllib follows the redirect;
# _xlsx_dicts parses it stdlib-only. A stale URL/parse failure degrades
# to {} and rankedlineage-only viral grouping, same as before.
ICTV_VMR_URL = "https://ictv.global/msl/current"
ICTV_RANK_COLS = {"realm": "domain", "phylum": "phylum",
                  "class": "class", "order": "order",
                  "family": "family", "genus": "genus",
                  "species": "species"}


_XLSX_NS = ("{http://schemas.openxmlformats.org"
           "/spreadsheetml/2006/main}")
_XLSX_RNS = ("{http://schemas.openxmlformats.org"
             "/officeDocument/2006/relationships}")


def _xlsx_dicts(p: Path, sheet: str) -> list[dict]:
    """read one sheet of an .xlsx (zip of XML) into header-keyed dicts.

    stdlib-only: openpyxl/pandas aren't installed in the run env and
    ICTV publishes the MSL release .xlsx-only since their site rework.
    """
    ns = _XLSX_NS
    with zipfile.ZipFile(p) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid = {s.get("name"): s.get(_XLSX_RNS + "id")
               for s in wb.iter(ns + "sheet")}[sheet]
        target = {r.get("Id"): r.get("Target") for r in rels}[rid]
        if not target.startswith("xl/"):
            target = "xl/" + target
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")):
                shared.append("".join(t.text or ""
                                       for t in si.iter(ns + "t")))
        rows: list[list[str]] = []
        with z.open(target) as f:
            for _ev, el in ET.iterparse(f, events=("end",)):
                if el.tag != ns + "row":
                    continue
                vals: dict[int, str] = {}
                for c in el:
                    j = 0
                    for ch in c.get("r", ""):
                        if ch.isalpha():
                            j = j * 26 + ord(ch) - 64
                        else:
                            break
                    j -= 1
                    v = c.find(ns + "v")
                    txt = v.text if v is not None and v.text else ""
                    if c.get("t") == "s" and txt:
                        txt = shared[int(txt)]
                    if j >= 0:
                        vals[j] = txt
                rows.append([vals.get(j, "") for j in
                             range(max(vals) + 1 if vals else 0)])
                el.clear()
    if not rows:
        return []
    header = rows[0]
    return [dict(zip(header, vals)) for vals in rows[1:]]


def load_ictv(cache: Path) -> dict[str, dict]:
    """lower-case species name -> {rank: name} from the ICTV MSL."""
    p = next((cache / n for n in ("ictv_vmr.xlsx", "ictv_vmr.csv",
                                  "vmr.csv") if (cache / n).exists()),
             cache / "ictv_vmr.xlsx")
    if not p.exists():
        try:
            download(ICTV_VMR_URL, p)
        except Exception as e:
            print(f"  ICTV MSL unavailable ({e}); viral selection uses "
                  "rankedlineage only", file=sys.stderr)
            return {}
    try:
        if p.suffix == ".xlsx":
            rows = _xlsx_dicts(p, "MSL")
        else:
            with open(p, encoding="utf-8", errors="replace") as f:
                rows = list(csv.DictReader(f))
    except Exception as e:
        print(f"  ICTV MSL unreadable ({e}); viral selection uses "
              "rankedlineage only", file=sys.stderr)
        return {}
    out: dict[str, dict] = {}
    for row in rows:
        lower = {k.strip().lower(): v for k, v in row.items() if k}
        rec = {rank: lower[col].strip()
               for col, rank in ICTV_RANK_COLS.items()
               if lower.get(col, "").strip()}
        sp = rec.get("species")
        if sp:
            out[sp.lower()] = rec
    return out


def attach_ictv_lineage(rows: list[dict],
                        ictv_map: dict[str, dict]) -> int:
    """Attach _ictv_lin by organism-name match; return match count.

    NCBI organism names and ICTV VMR species names drift in prefix
    wording ('Escherichia virus T4' vs 'Escherichia phage T4'), so the
    fallback index keys on the distinctive LAST token (strain/serotype
    tag like 't4'/'lambda') and requires at least one shared token.

    Bare-number last tokens are NOT distinctive: ICTV numbered species
    ('Alphapapillomavirus 3') are hundreds-deep per key and the
    shared-token check passes on the number itself, so the first
    candidate wins by accident -- 1,125 distinct NCBI species once
    collapsed into 'Fasceasvirus 1' (Inoviridae!) under this bug.
    Restricting the index to tokens containing a letter keeps real
    strain tags and species epithets while excluding numbered species.
    """
    by_last: dict[str, list] = defaultdict(list)
    for k, v in ictv_map.items():
        toks = k.split()
        if any(c.isalpha() for c in toks[-1]):
            by_last[toks[-1]].append((set(toks), v))
    n = 0
    for r in rows:
        name = (r.get("organism_name") or "").lower()
        toks = name.split()
        lin = ictv_map.get(name)
        if (lin is None and toks
                and any(c.isalpha() for c in toks[-1])):
            for kt, v in by_last.get(toks[-1], []):
                if kt & set(toks):
                    lin = v
                    break
        if lin:
            r["_ictv_lin"] = lin
            n += 1
    return n


# --- Pfam-A / pyhmmer fragment domain annotation (E5) --------------------

_CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
_RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def translate_frame(seq: str, frame: int) -> str:
    """Translate DNA string in frame 0..5 (0-2 fwd, 3-5 rev-comp)."""
    s = seq.translate(_RC_TRANS)[::-1] if frame >= 3 else seq
    off = frame % 3
    s = s.upper()
    n = (len(s) - off) // 3 * 3
    return "".join(_CODON_TABLE.get(s[i:i + 3], "X")
                   for i in range(off, off + n, 3))


def extract_orfs_for_fragment(seq: str, active_frame: str,
                              min_aa: int = 30) -> list[tuple[int, str]]:
    """Return [(frame_idx, peptide)] ORFs >= min_aa for a fragment.

    Uses active_frame (0..5) when known from GFF; falls back to all 6
    frames when active_frame is 6 (multi-frame) or NA (unannotated
    GenBank/VEuPathDB assembly), and skips pure non-coding windows (7).
    """
    if active_frame == "7":
        return []
    if active_frame in ("0", "1", "2", "3", "4", "5"):
        frames = [int(active_frame)]
    else:
        frames = list(range(6))
    out: list[tuple[int, str]] = []
    for f in frames:
        aa = translate_frame(seq, f)
        for seg in aa.split("*"):
            seg = seg.strip("X")
            if len(seg) >= min_aa:
                out.append((f, seg))
    if len(frames) > 1 and len(out) > 2:
        # Unannotated / multi-frame windows: out-of-frame translations emit
        # many short random stop-bounded runs (~9/frag); the true coding
        # frame(s) on a 500bp window are the longest ORFs.
        out.sort(key=lambda t: len(t[1]), reverse=True)
        out = out[:2]
    return out


def annotate_fragments_pfam(frag_path: Path, lab_path: Path,
                            cache: Path, workers: int = 4,
                            evalue: float = 1e-5,
                            min_aa: int = 30,
                            hmm_path: Path | None = None,
                            only_fids: set[str] | None = None) -> int:
    """Scan emitted fragments against Pfam-A via pyhmmer.hmmsearch.

    Updates lab_path in place: merges Pfam:PFxxxxx hits into domain_ids
    and upgrades unannotated rows ('NA' domain_ids on GenBank/GFF-less
    windows) to '' or their matched Pfam IDs so the E5 domain head
    receives uniform supervision across RefSeq and GenBank assemblies.
    Returns total number of (fragment, Pfam) hit pairs added.
    """
    import pyhmmer

    cleanup_hmm = False
    if hmm_path is None:
        hmm_path = cache / "Pfam-A.hmm"
        cleanup_hmm = True
        if not hmm_path.exists() or hmm_path.stat().st_size == 0:
            gz_path = cache / "Pfam-A.hmm.gz"
            if not gz_path.exists() or gz_path.stat().st_size == 0:
                print("downloading Pfam-A.hmm.gz (~400MB)...")
                download(PFAM_HMM_URL, gz_path, timeout=900)
            # HMMFile needs a plain seekable file, not a .gz stream
            part_hmm = cache / "Pfam-A.hmm.part"
            with gzip.open(gz_path, "rb") as fin, \
                    open(part_hmm, "wb") as fout:
                shutil.copyfileobj(fin, fout, 1 << 22)
            part_hmm.replace(hmm_path)
            gz_path.unlink()

    # 1. Read fragment active_frame from labels.tsv so annotated coding
    #    windows only translate their true reading frame.
    frame_of: dict[str, str] = {}
    with open(lab_path, encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            fid = row["frag_id"]
            if only_fids is not None and fid not in only_fids:
                continue
            frame_of[fid] = row.get("active_frame", "NA")

    # 2. Build in-memory digitized peptide dataset over all fragments.
    alpha = pyhmmer.easel.Alphabet.amino()
    seqs: list = []
    frag_ids: list[str] = []
    with open(frag_path, encoding="utf-8", errors="replace") as f:
        fid, buf = None, []
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if fid is not None and (only_fids is None or fid in only_fids):
                    for j, (fr, pep) in enumerate(extract_orfs_for_fragment(
                            "".join(buf), frame_of.get(fid, "NA"), min_aa)):
                        tag = f"{len(frag_ids)}".encode("ascii")
                        frag_ids.append(fid)
                        seqs.append(pyhmmer.easel.TextSequence(
                            name=tag, sequence=pep).digitize(alpha))
                fid = line[1:].split()[0]
                buf = []
            elif only_fids is None or fid in only_fids:
                buf.append(line)
        if fid is not None and (only_fids is None or fid in only_fids):
            for j, (fr, pep) in enumerate(extract_orfs_for_fragment(
                    "".join(buf), frame_of.get(fid, "NA"), min_aa)):
                tag = f"{len(frag_ids)}".encode("ascii")
                frag_ids.append(fid)
                seqs.append(pyhmmer.easel.TextSequence(
                    name=tag, sequence=pep).digitize(alpha))

    print(f"pyhmmer: scanning {len(seqs)} ORFs from {len(frame_of)} "
          f"fragments against {hmm_path.name} (cpus={workers})...")
    hits_by_frag: dict[str, set[str]] = defaultdict(set)

    def _collect_hits(top_hits) -> int:
        q = getattr(top_hits, "query", top_hits)
        raw_acc = (getattr(q, "accession", None)
                   or getattr(q, "name", None)
                   or getattr(top_hits, "query_accession", None)
                   or getattr(top_hits, "query_name", ""))
        acc_s = (raw_acc.decode("ascii")
                 if isinstance(raw_acc, bytes) else str(raw_acc))
        pf_id = acc_s.split(".")[0]
        label = (f"Pfam:{pf_id}" if pf_id.startswith("PF")
                 else f"HMM:{pf_id}")
        n_inc = 0
        for hit in top_hits:
            if hit.included and hit.evalue <= evalue:
                hname = (hit.name.decode("ascii")
                         if isinstance(hit.name, bytes)
                         else str(hit.name))
                hits_by_frag[frag_ids[int(hname)]].add(label)
                n_inc += 1
        return n_inc

    if seqs:
        if len(seqs) >= 20_000:
            # Two-stage scan on large corpora: a uniform 10% stride
            # identifies all Pfam families present in the corpus (any
            # domain meeting train_omniphyl's >=20-window floor has E>=2
            # hits in 10%; top-256 domains have E>=25 hits, P(miss)<1e-10),
            # then the remaining 90% of ORFs are scanned against the
            # top-1024 active HMMs (~7x total speedup).
            s1_seqs = seqs[::10]
            s2_seqs = [s for idx, s in enumerate(seqs) if idx % 10 != 0]
            s1_block = pyhmmer.easel.DigitalSequenceBlock(alpha, s1_seqs)
            scored_hmms: list[tuple[int, object]] = []
            with pyhmmer.plan7.HMMFile(str(hmm_path)) as hf:
                for n_h, top_hits in enumerate(
                        pyhmmer.hmmsearch(hf, s1_block,
                                          cpus=workers, E=evalue), 1):
                    n_inc = _collect_hits(top_hits)
                    if n_inc > 0:
                        scored_hmms.append((n_inc, top_hits.query))
                    if n_h % 4000 == 0:
                        print(f"  pyhmmer stage 1: {n_h} HMMs scanned "
                              f"({len(scored_hmms)} active)...")
            scored_hmms.sort(key=lambda t: t[0], reverse=True)
            active_hmms = [h for _, h in scored_hmms[:1024]]
            print(f"pyhmmer stage 1: {len(scored_hmms)} HMMs hit 10% "
                  f"stride; scanning remaining {len(s2_seqs)} ORFs against "
                  f"top {len(active_hmms)} HMMs...")
            if active_hmms and s2_seqs:
                s2_block = pyhmmer.easel.DigitalSequenceBlock(alpha, s2_seqs)
                for top_hits in pyhmmer.hmmsearch(active_hmms, s2_block,
                                                  cpus=workers, E=evalue):
                    _collect_hits(top_hits)
        else:
            block = pyhmmer.easel.DigitalSequenceBlock(alpha, seqs)
            with pyhmmer.plan7.HMMFile(str(hmm_path)) as hf:
                for top_hits in pyhmmer.hmmsearch(hf, block, cpus=workers,
                                                  E=evalue):
                    _collect_hits(top_hits)
    if cleanup_hmm:
        hmm_path.unlink(missing_ok=True)

    # 3. Rewrite labels.tsv in place with merged domain_ids.
    tmp_path = lab_path.with_suffix(".tsv.tmp")
    n_pairs = 0
    with open(lab_path, encoding="utf-8", errors="replace") as fin, \
            open(tmp_path, "w", newline="", encoding="utf-8") as fout:
        reader = csv.DictReader(fin, delimiter="\t")
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames,
                                delimiter="\t")
        writer.writeheader()
        for row in reader:
            fid = row["frag_id"]
            if only_fids is not None and fid not in only_fids:
                writer.writerow(row)
                continue
            cur = row.get("domain_ids", "NA")
            existing = (set() if not cur or cur == "NA"
                        else {t for t in cur.split(",") if t})
            added = hits_by_frag.get(fid, set())
            n_pairs += len(added - existing)
            merged = sorted(existing | added)
            # Every scanned fragment now has known domain status ("" when
            # no Pfam/GFF domain hit, rather than "NA" unannotated).
            row["domain_ids"] = ",".join(merged)
            writer.writerow(row)
    tmp_path.replace(lab_path)
    print(f"pyhmmer: annotated {len(hits_by_frag)} fragments "
          f"(+{n_pairs} new domain hits)")
    return n_pairs


# Eukaryotic window quotas (plan sec 2.3): mixed CDS/boundary windows
# and intron windows are rare under uniform draws but carry most of the
# splice/edge signal; uniform 0.3 boundary_frac cannot express the
# 4-strata split, so euk groups oversample then quota-fill.
EUK_STRATA = {"cds": 0.35, "boundary": 0.25,
              "intron_ncrna": 0.20, "intergenic": 0.20}
EUK_GROUPS = {"protozoa", "fungi", "plant", "invertebrate",
              "vertebrate_mammalian", "vertebrate_other"}
STRAT_OVER = 4


def euk_stratum(stats) -> str:
    """Strata bucket for a window's feature_stats dict (non-dict stats
    -- veupath tuple tier -- cannot stratify and land in intergenic)."""
    if not isinstance(stats, dict):
        return "intergenic"
    frac = stats.get("frac") or 0.0
    if frac >= 0.9:
        return "cds"
    if frac > 0:
        return "boundary"
    if (stats.get("intron") or 0) + (stats.get("rna") or 0) >= 0.5:
        return "intron_ncrna"
    return "intergenic"


def stratified_pick(cands: list, n_win: int, rng) -> list:
    """Quota-fill n_win windows by euk stratum; tag stats['stratum'].

    Under-filled strata (intronless genomes, unannotated contigs)
    release their quota to remaining pools in EUK_STRATA order so the
    assembly still emits its full budget.
    """
    pools: dict[str, list] = defaultdict(list)
    for c in cands:
        pools[euk_stratum(c[3])].append(c)
    sel = []
    for st, quota in EUK_STRATA.items():
        pool = pools[st]
        rng.shuffle(pool)
        take = min(len(pool), round(quota * n_win))
        sel.extend(pool[:take])
        pools[st] = pool[take:]
    rest = [c for st in EUK_STRATA for c in pools[st]]
    rng.shuffle(rest)
    sel.extend(rest[: max(0, n_win - len(sel))])
    for _s, _e, _f, st_d in sel:
        if isinstance(st_d, dict):
            st_d["stratum"] = euk_stratum(st_d)
    return sel


def slice_assembly(row: dict, gdir: Path, args, cache: Path):
    """Fetch one assembly, slice its nt-budgeted fragments, delete sources.

    Genome FASTAs/GFFs are transient per accession: nothing downstream
    reads genomes/, and hoarding thousands of assemblies overflows the
    ~20GB /kaggle/working quota.  Returns
    (row, label_source, [(seqid, s, e, frag, stats)], n_veu_unmatched).
    Each accession seeds its own rng (f"{seed}:{acc}") so fragment draws
    are independent of selection order and worker scheduling.
    """
    acc = row["assembly_accession"]
    try:
        req_gff = args.require_gff and row.get("_seq_source") != "genbank"
        fna, gff = fetch_fasta_and_gff(row, gdir, req_gff)
        # --veupath-groups keeps UCSC/VEuPathDB lookups off groups the
        # resource never covers (bacteria, viral, plant, vertebrates):
        # each miss otherwise costs ~2 HTTP round-trips per accession.
        veu = (fetch_veupathdb_cds(acc, cache)
               if args.veupath
               and (args.veupath_groups is None
                    or row["group"] in args.veupath_groups)
               else None)
        alias_groups = load_chrom_alias(acc, cache) if veu else {}
        label_source = ("veupathdb" if veu else
                        "refseq_gff" if gff else "none")
        feats = load_gff_features(gff) if gff else {}
        rng = random.Random(f"{args.seed}:{acc}")
        acc_budget = row.get("_nt_budget", args.nt_budget)
        # --nt-budget is per ACCESSION; each seqid draws a
        # length-proportional share so every nucleotide position is
        # equally likely to be sampled regardless of contig count.
        excl_seqids = set(args.exclude_seqids)
        seq_lens = {s: len(q) for s, q, _h in iter_fasta_gz(fna)
                    if s not in excl_seqids}
        total_len = sum(seq_lens.values())
        frags = []
        seq_meta: dict[str, tuple] = {}
        n_veu_unmatched = 0
        for seqid, seq, hdr in iter_fasta_gz(fna):
            if seqid in excl_seqids:
                continue
            # per-contig genetic code: majority transl_table across CDS
            # records (default 1 when the GFF lacks CDS or declares none)
            gc_votes = feats.get(seqid, {}).get("gcodes")
            gcode = (gc_votes.most_common(1)[0][0] if gc_votes else 1)
            rep = replicon_of(hdr, row["group"])
            seq_meta[seqid] = (rep, gcode)
            seq_budget = round(acc_budget * len(seq) / total_len)
            if rep in ("mitochondrion", "plastid"):
                # organelle floor (plan sec 2.3): >= 2 windows per
                # organelle replicon regardless of proportional share
                # (a 16 kb mito on a 3 Gb genome rounds to ~0)
                seq_budget = max(seq_budget,
                                 min(2 * args.frag_len_max, acc_budget))
            # >2x coverage is pure duplication -- caps tiny genomes
            # (small viruses, organelles) at their information content
            seq_budget = min(seq_budget, 2 * len(seq))
            if veu:
                iv = veupath_intervals(veu, alias_groups, seqid)
                if iv is None:
                    n_veu_unmatched += 1
                    stats_of = lambda s, e: None
                else:
                    stats_of = lambda s, e: coding_stats_iv(iv, s, e)
            else:
                stats_of = lambda s, e: feature_stats(feats, seqid, s, e)
            over = (STRAT_OVER
                    if (args.euk_stratified
                        and row["group"] in EUK_GROUPS)
                    else 1)
            cands = [(s, e, frag, stats_of(s, e))
                     for s, e, frag in slice_fragments(
                         seq, args.frag_len_min, args.frag_len_max,
                         seq_budget * over, args.max_amb_frac, rng)]
            # identical windows are pure duplication (small-virus and
            # repeat-heavy genomes saturate fast at the 2x cap)
            seen_frag: set[str] = set()
            cands = [c for c in cands
                     if c[2] not in seen_frag
                     and not seen_frag.add(c[2])]
            # Boundary stratification: mixed windows (0 < frac < 1) are
            # rare under uniform sampling but carry the candidacy signal;
            # subsample each bucket to hit --boundary-frac. stats may be a
            # feature_stats dict (refseq tier) or a (frac, n_bnd, boff)
            # tuple (veupath tier).
            bfrac = row.get("_bfrac", args.boundary_frac)
            if over > 1 and cands and isinstance(cands[0][3], dict):
                n_win = max(1, round(
                    seq_budget / ((args.frag_len_min
                                   + args.frag_len_max) / 2)))
                # CDS-anchored augmentation: on CDS-poor genomes
                # (vertebrate exomes ~1-2% of sequence, exons ~150bp vs
                # 500bp windows) uniform oversampling cannot supply the
                # cds/boundary quotas at ANY factor -- pools starve and
                # the release backfills with intron/intergenic, giving
                # ~natural density (audit euk_coding_share).  Anchor
                # extra candidates on CDS intervals so the pools fill;
                # stratified_pick still caps every stratum at quota,
                # so seq_budget and strata ceilings are unchanged.
                cds_ivs = feats.get(seqid, {}).get("cds") or []
                if cds_ivs:
                    fmin, fmax = args.frag_len_min, args.frag_len_max
                    L = len(seq)
                    # a >=0.9-frac window needs ~450bp of contiguous CDS
                    # inside it; only long intervals can host one
                    long_ivs = [iv for iv in cds_ivs
                                if iv[1] - iv[0] >= int(0.9 * fmin)]
                    for _ in range(2 * n_win):
                        if not long_ivs:
                            break
                        a, b = rng.choice(long_ivs)
                        fl = rng.randint(fmin, fmax)
                        lo, hi = max(0, b - fl), min(a, L - fl)
                        s = (rng.randint(lo, hi) if hi > lo
                             else max(0, min(L - fl, a)))
                        e = min(s + fl, L)
                        frag = seq[s:e]
                        st = stats_of(s, e)
                        if st is not None and frag not in seen_frag:
                            seen_frag.add(frag)
                            cands.append((s, e, frag, st))
                    # windows centered on ANY cds interval land mostly
                    # in the boundary stratum (short exons -> frac<0.9)
                    for _ in range(n_win // 2):
                        a, b = rng.choice(cds_ivs)
                        fl = rng.randint(fmin, fmax)
                        s = max(0, min(L - fl,
                                       (a + b) // 2 - fl // 2
                                       + rng.randint(-fl // 4,
                                                     fl // 4)))
                        e = min(s + fl, L)
                        frag = seq[s:e]
                        st = stats_of(s, e)
                        if st is not None and frag not in seen_frag:
                            seen_frag.add(frag)
                            cands.append((s, e, frag, st))
                cands = stratified_pick(cands, n_win, rng)
            elif bfrac > 0:
                def _frac(st):
                    return None if st is None else \
                        (st["frac"] if isinstance(st, dict) else st[0])
                mixed = [c for c in cands
                         if _frac(c[3]) is not None and
                         0 < _frac(c[3]) < 1]
                pure = [c for c in cands
                        if _frac(c[3]) is None or
                        not 0 < _frac(c[3]) < 1]
                n_b = min(len(mixed),
                          round(bfrac * len(cands)))
                n_nb = min(len(pure), len(cands) - n_b)
                cands = rng.sample(mixed, n_b) + rng.sample(pure, n_nb)
            frags.extend((seqid, s, e, frag, stats)
                         for s, e, frag, stats in cands)
        return row, label_source, frags, n_veu_unmatched, seq_meta
    finally:
        for name in (f"{acc}.fna.gz", f"{acc}.fna.gz.part",
                     f"{acc}.gff.gz", f"{acc}.gff.gz.part"):
            (gdir / name).unlink(missing_ok=True)
        # per-accession label caches are dead weight on the quota once
        # the assembly is sliced (kept under --offline-cache: those are
        # prefetched inputs shared across shards, not transient pulls)
        if OFFLINE_CACHE is None:
            (cache / f"{acc}.veupathGenes.gtf.gz").unlink(missing_ok=True)
            (cache / f"{acc}.chromAlias.txt").unlink(missing_ok=True)
            (cache / f"{acc}.veupath_genes.json").unlink(missing_ok=True)


# --out-plan / --from-plan plan TSV schema: everything needed to
# reconstruct a selected row for slicing plus the GTDB lineage the
# pick was bucketed on (NCBI ranks re-resolve from species_taxid).
PLAN_COLS = ["accession", "group", "seq_source", "rank_key",
             "rank_unresolved", "nt_budget", "species_taxid",
             "organism_name", "ftp_path"] + [f"gtdb_{r}" for r in RANKS]


def write_plan(rows: list[dict], path: Path) -> None:
    """Selection plan TSV consumed by --from-plan shard slices."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as pf:
        w = csv.writer(pf, delimiter="\t")
        w.writerow(PLAN_COLS)
        for r in rows:
            lin = r.get("_gtdb_lin") or {}
            w.writerow([r["assembly_accession"], r["group"],
                        r.get("_seq_source", "refseq"),
                        r.get("_rank_key") or "",
                        r.get("_rank_unresolved", "0"),
                        r.get("_nt_budget", ""),
                        r.get("species_taxid", ""),
                        r.get("organism_name", ""),
                        r.get("ftp_path", "")]
                       + [lin.get(rk, "") for rk in RANKS])


def load_plan(path: Path,
              exclude_accs: set[str] | None = None) -> list[dict]:
    # normalize: a versioned list must also drop unversioned plan
    # accessions (and vice versa), same as audit_corpus.load_exclusions
    exclude_accs = {a for e in (exclude_accs or set())
                    for a in (e, e.split(".")[0])}
    rows = []
    with open(path, encoding="utf-8", errors="replace") as pf:
        for r in csv.DictReader(pf, delimiter="\t"):
            acc = r.get("accession") or r.get("assembly_accession") or ""
            if acc in exclude_accs or acc.partition(".")[0] in exclude_accs:
                continue
            # refiner plans use assembly_accession/source instead of
            # accession/seq_source; accept either
            row = {"assembly_accession": (r.get("accession")
                                          or r["assembly_accession"]),
                   "group": r["group"],
                   "_seq_source": (r.get("seq_source")
                                   or r.get("source") or "refseq"),
                   "_rank_key": r.get("rank_key") or None,
                   "species_taxid": r.get("species_taxid", ""),
                   "organism_name": r.get("organism_name", ""),
                   "ftp_path": r.get("ftp_path", "")}
            if r.get("rank_unresolved") == "1":
                row["_rank_unresolved"] = "1"
            if (r.get("nt_budget") or "").isdigit():
                row["_nt_budget"] = int(r["nt_budget"])
            lin = {rk: r.get(f"gtdb_{rk}") or "" for rk in RANKS}
            lin = {k: v for k, v in lin.items() if v}
            if lin:
                row["_gtdb_lin"] = lin
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--groups", nargs="+", default=["bacteria", "viral"],
                    choices=GROUPS)
    ap.add_argument("--levels", default="Complete Genome,Chromosome")
    ap.add_argument("--one-per-rank", metavar="RANK", default=None,
                    help="sample assemblies per distinct value of this rank "
                         "(e.g. 'phylum') to diversify phylogenetic coverage")
    ap.add_argument("--per-rank-n", type=int, default=1,
                    help="assemblies to keep per rank value (default 1); "
                         "N>1 lets held-out genomes share rank vocabulary")
    ap.add_argument("--require-gff", action="store_true",
                    help="drop assemblies lacking a RefSeq GFF; default keeps "
                         "them with annotation labels masked")
    ap.add_argument("--nt-budget", type=int, default=100_000,
                    help="nucleotide budget per assembly (total bases sampled); "
                         "size-normalises fragment counts across genome sizes")
    ap.add_argument("--group-nt-total", type=int, default=0,
                    help="if >0, overrides --nt-budget: this total nucleotide "
                         "budget is split EVENLY across each group's selected "
                         "assemblies, so every group contributes equal bases "
                         "(sparse groups get deep per-genome coverage, "
                         "dominant groups thin)")
    ap.add_argument("--frag-len-min", type=int, default=500)
    ap.add_argument("--frag-len-max", type=int, default=500)
    ap.add_argument("--max-amb-frac", type=float, default=0.05)
    ap.add_argument("--euk-stratified", action="store_true",
                    help="eukaryotic groups oversample x%d and quota-"
                         "fill strata (cds/boundary/intron_ncrna/"
                         "intergenic per sec 2.3) instead of the "
                         "uniform boundary-frac mix" % STRAT_OVER)
    ap.add_argument("--boundary-frac", type=float, default=0.0,
                    help="target fraction of emitted fragments containing a "
                         "CDS boundary (mixed windows); 0 = uniform sampling. "
                         "Boundary windows are rare under uniform sampling, "
                         "which starves the candidacy head of positives")
    ap.add_argument("--veupath", action="store_true",
                    help="prefer VEuPathDB gene models (UCSC GenArk contrib "
                         "track VEuPathDBGeneModels) over RefSeq GFF when "
                         "available; falls back per-assembly")
    ap.add_argument("--genbank-groups", nargs="+", default=[],
                    choices=GROUPS, metavar="GROUP",
                    help="groups that additionally draw picks from GenBank "
                         "assemblies with no RefSeq twin (gbrs_paired_asm=na). "
                         "Use for underrepresented groups; picks are marked "
                         "seq_source=genbank in labels.tsv and are train-only "
                         "(build_split keeps val purely RefSeq, so label "
                         "noise in submitter-declared taxonomy can't leak "
                         "into the benchmark)")
    ap.add_argument("--genbank-extra", type=int, default=0,
                    help="genbank picks allowed for rank values already "
                         "covered by refseq (default 0 = pure gap-fill: "
                         "genbank only adds rank values refseq missed)")
    ap.add_argument("--genbank-levels",
                    default="Complete Genome,Chromosome,Scaffold,Contig",
                    help="assembly levels eligible for genbank picks; "
                         "broader than --levels since genbank is mostly "
                         "draft assemblies")
    ap.add_argument("--gtdb", action="store_true",
                    help="use GTDB r220 taxonomy (bac120/ar53) over NCBI "
                         "rankedlineage for bacterial and archaeal "
                         "selection and rank labels")
    ap.add_argument("--veupath-groups", nargs="+", default=None,
                    metavar="GROUP",
                    help="restrict VEuPathDB/UCSC lookups to these groups "
                         "(default: all groups when --veupath). VEuPathDB "
                         "covers eukaryotic pathogens/vectors only, so "
                         "bacteria, viral, plant and vertebrate lookups "
                         "are guaranteed misses that cost ~2 HTTP calls "
                         "per accession")
    ap.add_argument("--pfam-hmms", action="store_true",
                    help="run pyhmmer Pfam-A hmmsearch over emitted "
                         "fragments and merge Pfam:PFxxxxx hits into "
                         "domain_ids")
    ap.add_argument("--pfam-hmm-path", type=Path, default=None,
                    help="optional local HMM file for --pfam-hmms "
                         "(default downloads Pfam-A.hmm.gz into cache)")
    ap.add_argument("--pfam-evalue", type=float, default=1e-5,
                    help="E-value threshold for --pfam-hmms (default 1e-5)")
    ap.add_argument("--group-one-per-rank", default="",
                    help="comma map of per-group sampling rank overrides, "
                         "e.g. 'protozoa=species,fungi=species'")
    ap.add_argument("--group-per-rank-n", default="",
                    help="comma map of per-group quota overrides, "
                         "e.g. 'protozoa=5,fungi=3'")
    ap.add_argument("--group-genbank-rank", default="",
                    help="comma map of per-group rank overrides for the "
                         "GenBank pass (e.g. 'bacteria=family' to sample "
                         "uncultured bacterial MAGs at family level while "
                         "RefSeq stays at genus level)")
    ap.add_argument("--group-genbank-n", default="",
                    help="comma map of per-group quota overrides for the "
                         "GenBank pass (e.g. 'bacteria=1,fungi=3')")
    ap.add_argument("--group-nt-budget", default="",
                    help="comma map of per-group nucleotide budgets per "
                         "assembly, e.g. 'protozoa=75000,fungi=50000'")
    ap.add_argument("--group-levels", default="",
                    help="semicolon/colon or comma map of per-group RefSeq "
                         "assembly levels (use '|' inside level lists), e.g. "
                         "'protozoa=Complete Genome|Chromosome|Scaffold|Contig'")
    ap.add_argument("--include-mags", action="store_true",
                    help="allow GenBank MAGs/SAGs/environmental/uncultured "
                         "assemblies (excluded_from_refseq metagenome/single-"
                         "cell/environmental/genus-undefined) while still "
                         "blocking contaminated/chimeric/low-quality rows")
    ap.add_argument("--base-corpus", type=Path, default=None,
                    help="existing corpus dir (fragments.fna + labels.tsv) to "
                         "extend incrementally: pre-populates covered rank "
                         "counts and skips already-sliced accessions")
    ap.add_argument("--group-phylum-floor", default="",
                    help="comma map of per-group GTDB-only phylum "
                         "quotas, e.g. 'bacteria=1': after the genbank "
                         "pass, ensure at least N genbank picks per "
                         "GTDB phylum absent from all RefSeq picks "
                         "(plan sec 2.2 dark-matter floor)")
    ap.add_argument("--group-genus-floor", default="",
                    help="comma map of per-group genus-floor quotas, "
                         "e.g. 'bacteria=3,fungi=2': after the species "
                         "pass, a second selection at rank=genus tops "
                         "up genera under the floor (covered=species-"
                         "pass genus counts); floor picks may be "
                         "species-unresolved (tol-v1 pass 2)")
    ap.add_argument("--group-boundary-frac", default="",
                    help="comma map of per-group --boundary-frac "
                         "overrides, e.g. 'bacteria=0.3,protozoa=0.4'")
    ap.add_argument("--exclude-seqids", nargs="+", default=[],
                    help="skip these replicon accessions entirely when "
                         "slicing (plan sec 2.5: human NC_000021.9/"
                         "NC_000022.11/NC_012920.1 stay out of Stage-1 "
                         "so chr21/22/chrM refiner eval units are unseen)")
    ap.add_argument("--exclude-accessions", type=Path, default=None,
                    help="file of assembly accessions (one per line, "
                         "'#' comments ok, version optional) excluded "
                         "from selection -- benchmark holdouts (plan "
                         "2.5)")
    ap.add_argument("--drop-unresolved", action="store_true",
                    help="drop picks lacking a resolved value for the "
                         "selection rank (_unresolved + _gap:* pools) "
                         "instead of flagging them test-only; the "
                         "tol-v1 species pass uses this so only "
                         "name-resolved assemblies are kept")
    ap.add_argument("--tol-profile", type=Path, default=None,
                    help="declarative corpus profile JSON (e.g. "
                         "configs/tol_v1_corpus.json): 'defaults' "
                         "becomes argparse defaults, 'group_maps' "
                         "becomes --group-* map defaults, and "
                         "'include_accessions' pins accessions into "
                         "the selection (explicit flags still win)")
    ap.add_argument("--select-only", action="store_true",
                    help="run selection, write the plan (see "
                         "--out-plan), and exit before fetch/slice")
    ap.add_argument("--out-plan", type=Path, default=None,
                    help="write the final selection plan TSV "
                         "(accession, group, seq_source, rank_key, "
                         "rank_unresolved, nt_budget, species_taxid, "
                         "organism_name, ftp_path, gtdb_* ranks)")
    ap.add_argument("--from-plan", type=Path, default=None,
                    help="skip selection: load assemblies from an "
                         "--out-plan TSV and go straight to fetch/slice")
    ap.add_argument("--shard", default=None, metavar="I/N",
                    help="keep only assemblies where "
                         "crc32(accession) %% N == I (0-based) for "
                         "--from-plan shard slices across nodes")
    ap.add_argument("--prefetch", action="store_true",
                    help="with --from-plan: download each row's genomic "
                         "fna+gff into {--offline-cache|outdir/_ncbi_cache}"
                         "/raw_genomes/{acc[:7]}/ and exit (plan 4.2; "
                         "this mode keeps network access while "
                         "--offline-cache alone stays read-only)")
    ap.add_argument("--dl-workers", type=int, default=10,
                    help="prefetch download concurrency (NCBI/EBI throttle "
                         ">8-12 streams per IP)")
    ap.add_argument("--offline-cache", type=Path, default=None,
                    help="use DIR as cache and forbid all network "
                         "fetches: genomes resolve from "
                         "DIR/raw_genomes/{acc:0:7}/{acc}.{fna,gff}.gz "
                         "and summaries/taxdump/GTDB must already be "
                         "cached there (gg compute-node mode)")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="same cache layout as --offline-cache but "
                         "network fetches stay allowed (a prefetch/ "
                         "login-node pass can warm the cache a later "
                         "--offline-cache run reads back). "
                         "--offline-cache wins when both are given")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    # --tol-profile resolves BEFORE parse_args so its values become
    # defaults that explicit CLI flags still override.
    pre_args, _ = ap.parse_known_args()
    prof = {}
    if pre_args.tol_profile:
        prof = json.loads(pre_args.tol_profile.read_text())
        ap.set_defaults(**prof.get("defaults", {}))
        flag_of = {"one_per_rank": "group_one_per_rank",
                   "per_rank_n": "group_per_rank_n",
                   "genbank_rank": "group_genbank_rank",
                   "genbank_n": "group_genbank_n",
                   "nt_budget": "group_nt_budget",
                   "levels": "group_levels",
                   "genus_floor": "group_genus_floor",
                   "phylum_floor": "group_phylum_floor",
                   "boundary_frac": "group_boundary_frac"}
        for mkey, fname in flag_of.items():
            if prof.get("group_maps", {}).get(mkey):
                ap.set_defaults(**{fname: ",".join(
                    f"{g}={v}" for g, v in
                    prof["group_maps"][mkey].items())})
    args = ap.parse_args()
    if args.offline_cache:
        global OFFLINE, OFFLINE_CACHE
        OFFLINE_CACHE = args.offline_cache
        # --prefetch WRITES the offline cache (downloads stay legal);
        # slicing with --offline-cache alone reads it (downloads raise).
        OFFLINE = not args.prefetch

    rng = random.Random(args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)
    cache = (args.offline_cache or args.cache_dir
             or (args.outdir / "_ncbi_cache"))
    # transient genome downloads. OMNIPHYL_GENOMES_DIR lets the runner put
    # them outside the persisted corpus dir (Kaggle captures everything
    # under /kaggle/working as kernel output -- leftover in-flight
    # vertebrate genomes were ~4.4GB of a 5GB output pull).
    gdir = Path(os.environ.get("OMNIPHYL_GENOMES_DIR",
                               args.outdir / "genomes"))
    levels = set(args.levels.split(","))
    skipped: list[dict] = []

    grp_rank = parse_group_map(args.group_one_per_rank, str)
    grp_n = parse_group_map(args.group_per_rank_n, int)
    grp_gb_rank = parse_group_map(args.group_genbank_rank, str)
    grp_gb_n = parse_group_map(args.group_genbank_n, int)
    grp_budget = parse_group_map(args.group_nt_budget, int)
    grp_levels = {
        k: set(v.replace("|", ",").split(","))
        for k, v in parse_group_map(args.group_levels, str).items()
    }
    grp_floor = parse_group_map(args.group_genus_floor, int)
    grp_phfloor = parse_group_map(args.group_phylum_floor, int)
    grp_bfrac = parse_group_map(args.group_boundary_frac, float)

    base_accs: set[str] = set()
    base_rank_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int))
    base_n_frags = 0
    if args.base_corpus:
        b_fna = args.base_corpus / "fragments.fna"
        b_lab = args.base_corpus / "labels.tsv"
        if not (b_fna.exists() and b_lab.exists()):
            raise SystemExit(
                f"--base-corpus {args.base_corpus} missing fragments.fna "
                "or labels.tsv")
        seen_acc_rank: set[tuple[str, str, str]] = set()
        with open(b_lab, encoding="utf-8", errors="replace") as bf:
            for row in csv.DictReader(bf, delimiter="\t"):
                base_n_frags += 1
                acc = row["accession"]
                grp = row.get("group", "")
                base_accs.add(acc)
                for rk in {grp_rank.get(grp, args.one_per_rank),
                           grp_gb_rank.get(grp, grp_rank.get(grp, args.one_per_rank))}:
                    if rk and row.get(rk):
                        key = (grp, rk, acc, row[rk])
                        if key not in seen_acc_rank:
                            seen_acc_rank.add(key)
                            base_rank_counts[(grp, rk)][row[rk]] += 1
        print(f"base corpus: {len(base_accs)} accessions, "
              f"{base_n_frags} fragments loaded from {args.base_corpus}")

    user_excl: set[str] = set()
    if args.exclude_accessions:
        for ln in args.exclude_accessions.read_text().splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                user_excl.add(ln)
                user_excl.add(ln.split(".")[0])
        print(f"exclude-accessions: {len(user_excl)} "
              f"<- {args.exclude_accessions}")
    excl_all = base_accs | user_excl

    # --from-plan rows carry their own _gtdb_lin columns; skipping the
    # GTDB load also keeps plan shards from needing the release files.
    gtdb_map = (load_gtdb_taxonomy(cache, set(args.groups)
                                   | set(args.genbank_groups))
                if args.gtdb and not args.from_plan else {})
    # CheckM QC only matters when MAGs/SAGs are eligible (the genbank
    # gap-fill path); refseq-only runs don't need the big metadata tar.
    gtdb_qc = (load_gtdb_metadata(cache, set(args.groups)
                                  | set(args.genbank_groups))
               if (args.gtdb and args.include_mags
                   and not args.from_plan) else {})
    ictv_map = (load_ictv(cache)
                if "viral" in args.groups and not args.from_plan
                else {})

    # 1-2. summaries + selection (with GFF HEAD-check pre-filter)
    gb_groups = set(args.genbank_groups)
    gb_levels = set(args.genbank_levels.split(","))
    selected = []
    if args.from_plan:
        selected = load_plan(args.from_plan, exclude_accs=excl_all)
        print(f"from-plan: {len(selected)} assemblies "
              f"<- {args.from_plan}")
    for g in ([] if args.from_plan else args.groups):
        g_rank = grp_rank.get(g, args.one_per_rank)
        g_per_n = grp_n.get(g, args.per_rank_n)
        g_gb_rank = grp_gb_rank.get(g, g_rank)
        g_gb_n = grp_gb_n.get(g, g_per_n)
        g_lvls = grp_levels.get(g, levels)
        g_nt = grp_budget.get(g, args.nt_budget)
        init_cov = dict(base_rank_counts.get((g, g_rank), {}))

        rows = load_summary(g, cache)
        if gtdb_map and g in ("archaea", "bacteria"):
            attach_gtdb_lineage(rows, gtdb_map, gtdb_qc)
        if ictv_map and g == "viral":
            print(f"  {g}: ICTV matched "
                  f"{attach_ictv_lineage(rows, ictv_map)} species")
        sel = select_assemblies(rows, g_lvls, g_rank,
                                rng, skipped, args.workers,
                                tax_resolver=resolve_taxonomy,
                                cache=cache, per_rank_n=g_per_n,
                                require_gff=args.require_gff,
                                covered=init_cov if init_cov else None,
                                covered_n=0,
                                include_mags=args.include_mags,
                                exclude_accs=excl_all,
                                drop_unresolved=args.drop_unresolved)
        g_floor = grp_floor.get(g)
        if g_floor:
            # genus-floor pass (tol-v1 pass 2): top up genera under
            # the floor from the same RefSeq pool; species-pass picks
            # count as covered so only under-floor genera draw picks.
            need_tids = {r.get("species_taxid") for r in sel
                         if r.get("species_taxid")
                         and not r.get("_gtdb_lin")}
            sel_tmap = (resolve_taxonomy(need_tids, cache)
                        if need_tids else {})
            cov_g: dict[str, int] = {}
            for r in sel:
                lin = (r.get("_gtdb_lin")
                       or sel_tmap.get(r.get("species_taxid", ""), {}))
                gv = lin.get("genus")
                if gv:
                    cov_g[gv] = cov_g.get(gv, 0) + 1
            fl_sel = select_assemblies(
                rows, g_lvls, "genus", rng, skipped, args.workers,
                tax_resolver=resolve_taxonomy, cache=cache,
                per_rank_n=g_floor, require_gff=args.require_gff,
                covered=cov_g, covered_n=0,
                include_mags=args.include_mags,
                exclude_accs=excl_all)
            for r in fl_sel:
                r["_floor"] = "1"
            sel.extend(fl_sel)
            print(f"  {g}: genus floor {g_floor}/genus -> "
                  f"+{len(fl_sel)}")
        n_refseq = len(sel)
        n_gb = 0
        if g in gb_groups:
            # GenBank pass: keep only assemblies with no RefSeq twin,
            # then top up rank values using deficit-aware covered counts
            # (max(0, g_gb_n - covered[key]) + genbank_extra).
            # GFF stays optional (genbank annotation is sparse) and picks
            # are never flagged test-only — genbank rows are train-only
            # via seq_source.
            gb_init_cov = dict(base_rank_counts.get((g, g_gb_rank), {}))
            cov_counts: dict[str, int] = defaultdict(int, gb_init_cov)
            if g_gb_rank == g_rank:
                for r in sel:
                    # floor picks carry genus rank keys; counting them
                    # at the species rank would pollute coverage
                    if ("_rank_key" in r and not r.get("_floor")):
                        cov_counts[r["_rank_key"]] += 1
            else:
                sel_tids = {r.get("species_taxid") for r in sel
                            if r.get("species_taxid")}
                sel_tmap = (resolve_taxonomy(sel_tids, cache)
                            if sel_tids else {})
                for r in sel:
                    lin = (r.get("_gtdb_lin")
                           or sel_tmap.get(r.get("species_taxid", ""), {}))
                    if g_gb_rank and lin.get(g_gb_rank):
                        cov_counts[lin[g_gb_rank]] += 1
            gb_rows = [r for r in load_summary(g, cache, source="genbank")
                       if (r.get("gbrs_paired_asm") or "na").strip()
                       in ("", "na")]
            if gtdb_map and g in ("archaea", "bacteria"):
                attach_gtdb_lineage(gb_rows, gtdb_map, gtdb_qc)
            gb_sel = select_assemblies(
                gb_rows, gb_levels, g_gb_rank, rng, skipped,
                args.workers, tax_resolver=resolve_taxonomy, cache=cache,
                per_rank_n=g_gb_n, require_gff=False,
                covered=dict(cov_counts), covered_n=args.genbank_extra,
                mark_unresolved=False,
                include_mags=args.include_mags,
                exclude_accs=excl_all)
            for r in gb_sel:
                r["_seq_source"] = "genbank"
            n_gb = len(gb_sel)
            sel.extend(gb_sel)
            g_phf = grp_phfloor.get(g)
            if g_phf and gtdb_map:
                # GTDB-only phylum floor: phyla absent from all refseq
                # picks get >= g_phf genbank picks even when their
                # families are already covered at the genbank rank
                covered_phy = {(r.get("_gtdb_lin") or {}).get("phylum")
                               for r in sel}
                covered_phy.discard(None)
                ph_sel = select_assemblies(
                    gb_rows, gb_levels, "phylum", rng, skipped,
                    args.workers, tax_resolver=resolve_taxonomy,
                    cache=cache, per_rank_n=g_phf,
                    require_gff=False,
                    covered={phy: g_phf for phy in covered_phy},
                    covered_n=0, mark_unresolved=False,
                    include_mags=args.include_mags,
                    exclude_accs=excl_all | {
                        r["assembly_accession"] for r in sel})
                for r in ph_sel:
                    r["_seq_source"] = "genbank"
                sel.extend(ph_sel)
                print(f"  {g}: GTDB phylum floor -> +{len(ph_sel)}")
        for r in sel:
            r["_nt_budget"] = (args.group_nt_total // len(sel)
                               if args.group_nt_total and sel else g_nt)
            r["_bfrac"] = grp_bfrac.get(g, args.boundary_frac)
        tag = "GFF required" if args.require_gff else "GFF optional"
        print(f"{g} (rank={g_rank}, n={g_per_n}, nt={g_nt}): "
              f"{len(rows)} assemblies -> {n_refseq} selected"
              + (f" (+{n_gb} genbank)" if g in gb_groups else "")
              + f" ({tag})")
        selected.extend(sel)

    # pinned accessions (tol-profile include_accessions: host anchors
    # that must survive selection regardless of the rank lottery)
    if prof.get("include_accessions") and not args.from_plan:
        have = {r["assembly_accession"] for r in selected}
        for ent in prof["include_accessions"]:
            ent = ent if isinstance(ent, dict) else {"accession": ent}
            acc = ent["accession"]
            if acc in have:
                continue
            found = None
            for g in ([ent["group"]] if ent.get("group")
                      else args.groups):
                found = next((r for r in load_summary(g, cache)
                              if r["assembly_accession"] == acc), None)
                if found:
                    break
            if found is None:
                print(f"  include-accession {acc}: not found",
                      file=sys.stderr)
                continue
            if ent.get("nt_budget"):
                found["_nt_budget"] = int(ent["nt_budget"])
            if ent.get("boundary_frac") is not None:
                found["_bfrac"] = float(ent["boundary_frac"])
            selected.append(found)
            have.add(acc)
            print(f"  include-accession {acc} pinned "
                  f"({found['group']})")

    if args.out_plan or args.select_only:
        plan_path = (args.out_plan
                     or args.outdir / "tol_v1_selection.tsv")
        write_plan(selected, plan_path)
        print(f"wrote selection plan ({len(selected)} assemblies) "
              f"-> {plan_path}")
    if args.select_only:
        return
    if args.prefetch:
        if not args.from_plan:
            sys.exit("--prefetch requires --from-plan")
        n_fail = prefetch_plan(selected,
                               OFFLINE_CACHE or args.cache_dir
                               or (args.outdir / "_ncbi_cache"),
                               args.dl_workers, args.require_gff)
        print(f"prefetch: {len(selected) - n_fail}/{len(selected)} "
              f"accessions ok")
        if n_fail:
            sys.exit(f"prefetch: {n_fail} accessions failed")
        return
    if args.shard:
        i_s, n_s = args.shard.split("/", 1)
        si, sn = int(i_s), int(n_s)
        if not 0 <= si < sn:
            raise SystemExit(f"--shard needs 0 <= I < N: {args.shard}")
        selected = [r for r in selected
                    if zlib.crc32(r["assembly_accession"].encode())
                    % sn == si]
        print(f"shard {si}/{sn}: {len(selected)} assemblies")

    # 3. taxonomy labels (resolved for all selected upfront so the
    #    per-accession workers return fully-labelled records)
    taxids = {r["species_taxid"] for r in selected
              if r.get("species_taxid")}
    tax_map = resolve_taxonomy(taxids, cache)

    # the pool dispatches futures in submission order, so completion
    # order ~= group order: on a wall-clock-capped run (Kaggle's 12h) the
    # tail groups (viral, vertebrates) would never start. Shuffling makes
    # every prefix of the run a representative sample of all groups and
    # turns each resume into proportional coverage. Deterministic: rng is
    # seeded from --seed.
    rng.shuffle(selected)

    # 4. fetch + fragment + emit (streaming). Each assembly's fragments
    #    are written as soon as its worker finishes, so neither RAM nor
    #    disk ever holds more than ~`workers` genomes' worth at once --
    #    buffering all results until the end is what pushed the Kaggle
    #    ~20GB quota over the edge on the eukaryote groups. Emit order is
    #    completion order (nondeterministic across runs); frag_ids stay
    #    unique and downstream consumers shuffle anyway.
    frag_path = args.outdir / "fragments.fna"
    lab_path = args.outdir / "labels.tsv"
    skip_path = args.outdir / "skipped.tsv"
    n_frags = base_n_frags
    n_ok = 0
    new_fids: set[str] = set()
    f_mode = "w"
    if args.base_corpus:
        if (args.base_corpus / "fragments.fna").resolve() != frag_path.resolve():
            shutil.copy2(args.base_corpus / "fragments.fna", frag_path)
            shutil.copy2(args.base_corpus / "labels.tsv", lab_path)
        f_mode = "a"
    with open(frag_path, f_mode) as ff, open(lab_path, f_mode, newline="") as lf:
        w = csv.writer(lf, delimiter="\t")
        if f_mode == "w":
            w.writerow(["frag_id", "accession", "seqid", "start", "end",
                        "length", "taxid", "group", "rank_unresolved",
                        "seq_source", "coding", "label_source", "coding_frac",
                        "boundary", "n_boundaries", "boundary_offset"] +
                       RANKS +
                       ["intron_frac", "rna_frac", "active_frame",
                        "struct_flags", "domain_ids",
                        "replicon", "gcode", "sample_stratum",
                        "tax_source",
                        "gtdb_phylum", "gtdb_family",
                        "gtdb_genus", "gtdb_species"])
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(slice_assembly, r, gdir, args, cache): r
                    for r in selected}
            for n_done, fut in enumerate(as_completed(futs), 1):
                row = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    print(f"  FAILED {row['assembly_accession']}: {e}",
                          file=sys.stderr)
                    skipped.append(
                        {"accession": row["assembly_accession"],
                         "group": row["group"],
                         "reason": f"fetch_error: {e}"})
                else:
                    row, label_source, frags, n_veu_unmatched, seq_meta = res
                    tax, tax_src = merge_taxonomy(row, tax_map)
                    tax = tax_domain_fallback(tax, row["group"])
                    gtdb_lin = row.get("_gtdb_lin") or {}
                    for seqid, s, e, frag, stats in frags:
                        fid = (f"{row['assembly_accession']}|{seqid}"
                               f"|{s}-{e}")
                        new_fids.add(fid)
                        ff.write(f">{fid}\n")
                        for i2 in range(0, len(frag), 70):
                            ff.write(frag[i2:i2 + 70] + "\n")
                        if stats is None:
                            frac_s = bnd_s = nb_s = boff_s = ""
                            intr_s = rna_s = frame_s = flag_s = dom_s = "NA"
                            frac = None
                        elif isinstance(stats, dict):  # refseq_gff tier
                            frac = stats["frac"]
                            frac_s = f"{frac:.4f}"
                            bnd_s = "1" if 0 < frac < 1 else "0"
                            nb_s = str(stats["n_bnd"])
                            boff_s = (f"{stats['boff']:.4f}"
                                      if stats["boff"] is not None else "")
                            intr_s = f"{stats['intron']:.4f}"
                            rna_s = f"{stats['rna']:.4f}"
                            frame_s = str(stats["frame"])
                            flag_s = str(stats["flags"])
                            # "" = annotated, no domains; "NA" = none
                            dom_s = ",".join(stats["domains"])
                        else:                        # veupath tuple tier
                            frac, n_bnd, boff = stats
                            frac_s = f"{frac:.4f}"
                            bnd_s = "1" if 0 < frac < 1 else "0"
                            nb_s = str(n_bnd)
                            boff_s = (f"{boff:.4f}"
                                      if boff is not None else "")
                            intr_s = rna_s = frame_s = flag_s = dom_s = "NA"
                        cod = ("NA" if stats is None else
                               "NA" if (isinstance(stats, dict)
                                        and stats.get("te_orf"))
                               else "coding" if frac >= 0.5
                               else "non-coding")
                        rep_s, gcode_i = seq_meta.get(
                            seqid, ("nuclear_or_chrom", 1))
                        w.writerow(
                            [fid, row["assembly_accession"], seqid, s, e,
                             len(frag), row.get("species_taxid", ""),
                             row["group"],
                             row.get("_rank_unresolved", "0"),
                             row.get("_seq_source", "refseq"),
                             cod, label_source,
                             frac_s, bnd_s, nb_s, boff_s] +
                            [tax.get(r, "") or "" for r in RANKS] +
                            [intr_s, rna_s, frame_s, flag_s, dom_s,
                             rep_s, str(gcode_i),
                             (stats.get("stratum", "uniform")
                              if isinstance(stats, dict) else "uniform"),
                             tax_src,
                             gtdb_lin.get("phylum", ""),
                             gtdb_lin.get("family", ""),
                             gtdb_lin.get("genus", ""),
                             gtdb_lin.get("species", "")])
                        n_frags += 1
                    if n_veu_unmatched:
                        print(f"  {row['assembly_accession']}: "
                              f"{n_veu_unmatched} seqids unmatched to "
                              f"VEuPathDB chrom names (NA labels)",
                              file=sys.stderr)
                    n_ok += 1
                    # flush per assembly: the Kaggle 12h kill can land
                    # mid-stream, and Python's stdio buffering would
                    # otherwise lose the last few emitted fragments
                    ff.flush()
                    lf.flush()
                if n_done % max(1, len(selected) // 20) == 0:
                    free_gb = shutil.disk_usage(args.outdir).free / 1e9
                    print(f"  processed {n_done}/{len(selected)} "
                          f"({n_frags} frags, {free_gb:.1f} GB free)")
    print(f"downloaded+sliced {n_ok}/{len(selected)} genomes")
    print(f"wrote {n_frags} fragments -> {frag_path}")

    if args.pfam_hmms:
        annotate_fragments_pfam(
            frag_path, lab_path, cache,
            workers=args.workers, evalue=args.pfam_evalue,
            hmm_path=args.pfam_hmm_path,
            only_fids=new_fids if args.base_corpus else None)

    with open(skip_path, "w", newline="") as sf:
        sw = csv.DictWriter(sf, fieldnames=["accession", "group", "reason"],
                            delimiter="\t")
        sw.writeheader()
        sw.writerows(skipped)
    print(f"skipped {len(skipped)} assemblies -> {skip_path}")

    manifest = {
        "args": {k: (str(v) if isinstance(v, Path) else v)
                 for k, v in vars(args).items()},
        "groups": args.groups,
        "genomes_downloaded": n_ok,
        "genomes_skipped": len(skipped),
        "fragments": n_frags,
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "sources": {
            "summaries": f"{NCBI_BASE}/<group>/assembly_summary.txt",
            "taxonomy": TAXDUMP_URL + " (rankedlineage.dmp)",
            "gtdb": (f"{GTDB_BASE}/{{bac120,ar53}}_taxonomy_{GTDB_RELEASE}"
                     ".tsv.gz" if args.gtdb else None),
            "pfam": (PFAM_HMM_URL if args.pfam_hmms else None),
        },
    }
    (args.outdir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
