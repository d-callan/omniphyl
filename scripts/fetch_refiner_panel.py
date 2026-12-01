#!/usr/bin/env python3
"""Resolve the Stage-2 Refiner panel (configs/refiner_tol_panel.json)
to exact assembly accessions and write a selection ledger TSV.

Plan sec 3.2 / 4.2: run once at prefetch time (--out-plan) alongside
fetch_refseq_corpus.py --select-only; the plan is consumed by the same
prefetch/shard machinery downstream. All 16 heldout units are also
emitted via --emit-exclusions for stage-1 --exclude-accessions so a
heldout assembly can never leak into Stage-1.

Each panel entry resolves by pinned ``accession`` or by species
(+optional ``strain``) match inside the group's assembly_summary,
preferring reference/representative genomes then Complete/Chromosome
level. Exits nonzero on unresolved entries unless --allow-missing.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_refseq_corpus as frc  # noqa: E402

# assembly_summary_refseq.txt names phages "Escherichia virus T4" where
# the plan uses the ICTV-parallel "Escherichia phage T4".
_TOKEN_SYNONYMS = {"phage": "virus"}

_LEVEL_RANK = {"Complete Genome": 0, "Chromosome": 1,
               "Scaffold": 2, "Contig": 3}

PLAN_COLS = ["assembly_accession", "role", "group", "species",
             "organism_name", "species_taxid", "source", "ftp_path",
             "include_seqids", "exclude_seqids", "max_bp",
             "genetic_code", "note"]


def _tokens(name: str) -> set[str]:
    toks = {t.strip(".,()[]") for t in name.lower().split()}
    return {_TOKEN_SYNONYMS.get(t, t) for t in toks if t}


def resolve_entry(entry: dict, rows: list[dict],
                  prefer_cat: list[str], defaults: dict):
    """Return the best assembly_summary row for one panel entry."""
    acc = entry.get("accession")
    if acc:
        hits = [r for r in rows
                if r["assembly_accession"] == acc
                or r["assembly_accession"].split(".")[0] == acc.split(".")[0]]
        return hits[0] if hits else None
    spec_toks = _tokens(entry["species"])
    strain = (entry.get("strain") or "").lower()
    cands = []
    for r in rows:
        org = (r.get("organism_name") or "").lower()
        infra = (r.get("infraspecific_name") or "").lower()
        if not spec_toks <= _tokens(org):
            continue
        if strain and strain not in org and strain not in infra:
            continue
        cat_rank = (0 if r.get("refseq_category") in prefer_cat else 1)
        lvl_rank = _LEVEL_RANK.get(r.get("assembly_level"), 4)
        ver = int((r["assembly_accession"].split(".")[1] or 0))
        cands.append(((cat_rank, lvl_rank, -ver, r["assembly_accession"]),
                      r))
    return min(cands, key=lambda t: t[0])[1] if cands else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", required=True, type=Path,
                    help="configs/refiner_tol_panel.json")
    ap.add_argument("--out-plan", required=True, type=Path,
                    help="resolved selection ledger TSV")
    ap.add_argument("--cache-dir", type=Path, default=Path("cache"),
                    help="assembly_summary cache dir (same layout as "
                         "fetch_refseq_corpus.py --cache-dir)")
    ap.add_argument("--emit-exclusions", type=Path, default=None,
                    help="write heldout accessions for stage-1 "
                         "--exclude-accessions")
    ap.add_argument("--allow-missing", action="store_true",
                    help="warn instead of failing on unresolved entries")
    args = ap.parse_args()

    cfg = json.loads(args.panel.read_text())
    defaults = cfg.get("defaults", {})
    prefer_cat = defaults.get(
        "prefer_refseq_category",
        ["reference genome", "representative genome"])
    max_bp_def = defaults.get("max_bp", 25_000_000)

    # one summary pass per (source, group) actually used by the panel
    needed = {(e.get("source", "refseq"), e["group"])
              for e in cfg["entries"]}
    summaries = {(src, g): frc.load_summary(g, args.cache_dir, src)
                 for src, g in sorted(needed)}

    out_rows, missing = [], []
    train_accs, heldout_accs = set(), set()
    for e in cfg["entries"]:
        src = e.get("source", "refseq")
        row = resolve_entry(e, summaries[(src, e["group"])],
                            prefer_cat, defaults)
        if row is None:
            missing.append(f"{e['role']}:{e['species']}")
            continue
        acc = row["assembly_accession"]
        if e["role"] == "heldout":
            heldout_accs.add(acc)
        else:
            train_accs.add(acc)
        out_rows.append([
            acc, e["role"], e["group"], e["species"],
            row.get("organism_name", ""),
            row.get("taxid", "") or row.get("species_taxid", ""),
            src, row.get("ftp_path", ""),
            ";".join(e.get("include_seqids", [])),
            ";".join(e.get("exclude_seqids", [])),
            str(e.get("max_bp", max_bp_def)),
            str(e.get("genetic_code", 1)),
            e.get("note", "")])

    if missing:
        print("UNRESOLVED panel entries:", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        if not args.allow_missing:
            return 1

    args.out_plan.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_plan, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(PLAN_COLS)
        w.writerows(out_rows)
    n_train = sum(1 for r in out_rows if r[1] == "train")
    n_hold = sum(1 for r in out_rows if r[1] == "heldout")
    print(f"plan: {n_train} train / {n_hold} heldout accessions -> "
          f"{args.out_plan}")

    if args.emit_exclusions:
        # heldout-by-seqid entries share their accession with a train
        # anchor (human chr21/22/chrM on GRCh38): excluding the
        # accession would drop the anchor, so those are filtered at
        # seqid level via exclude_seqids, not here.
        excl = heldout_accs - train_accs
        keys = excl | {a.split(".")[0] for a in excl}
        args.emit_exclusions.parent.mkdir(parents=True, exist_ok=True)
        with open(args.emit_exclusions, "w") as f:
            f.write("# refiner held-out eval units (sec 3.2) -- "
                    "auto-emitted by fetch_refiner_panel.py\n")
            for acc in sorted(keys):
                f.write(acc + "\n")
        print(f"exclusions: {len(keys)} accession keys -> "
              f"{args.emit_exclusions}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
