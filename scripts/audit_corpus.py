#!/usr/bin/env python3
"""Corpus QC hard gate (plan sec 4.3 step 4).

Runs after shard merge + contaminant screen, BEFORE any GPU spend:
any failed invariant exits 1 so the SLURM chain (afterok) stops.

Checks (all hard-fail):
  1. zero windows from --exclude-accessions assemblies, and zero
     windows on --exclude-seqids replicons (human chr21/22/chrM).
  2. every NCBI group + organelle replicons present; when --plan is
     given, each group's distinct accession count >= --min-coverage of
     the plan's; zero placeholder tokens (uncultured/unidentified/
     metagenome/environmental/bare Candidatus) in genus/species vocab.
  3. eukaryotic groups' coding-window share inside
     --euk-coding-lo/--euk-coding-hi (stratification sanity: a 98%
     intergenic corpus means the region quota silently failed).
  4. domain vocabulary (domain_ids on >= --domain-min-windows windows)
     >= --domain-head-k.

Emits a JSON report next to --labels (or --report) either way.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

NCBI_GROUPS = {"archaea", "bacteria", "fungi", "invertebrate", "plant",
               "protozoa", "vertebrate_mammalian", "vertebrate_other",
               "viral"}
EUK_GROUPS = {"protozoa", "fungi", "plant", "invertebrate",
              "vertebrate_mammalian", "vertebrate_other"}
ORGANELLE_REPLICONS = {"mitochondrion", "plastid"}

# mirrors fetch_refseq_corpus.PLACEHOLDER_RE (kept local so the gate
# runs standalone against any labels.tsv).  Genus and species get
# different rules: "Candidatus X" IS the NCBI genus name for candidatus
# taxa (hundreds of real genera) and stays, but "Candidatus X" and
# "Candidatus X sp." as a SPECIES are unnamed-species placeholders.
PLACEHOLDER_RE = re.compile(
    r"uncultured|unidentified|unclassified|metagenom|environmental"
    r"|^\s*candidatus\s*$", re.I)
SPECIES_CANDIDATUS_RE = re.compile(
    r"^candidatus\s+\S+(\s+sp\.?)?$", re.I)


def load_exclusions(path: Path | None) -> set[str]:
    if not path:
        return set()
    out = set()
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
            out.add(line.split(".")[0])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True, type=Path,
                    help="labels.tsv (post screen_contaminants)")
    ap.add_argument("--plan", type=Path, default=None,
                    help="selection plan TSV (tol_v1_selection.tsv) for "
                         "per-group coverage checks")
    ap.add_argument("--exclude-accessions", type=Path, default=None)
    ap.add_argument("--exclude-seqids", nargs="+",
                    default=["NC_000021.9", "NC_000022.11",
                             "NC_012920.1"])
    ap.add_argument("--min-coverage", type=float, default=0.9,
                    help="fraction of each group's planned accessions "
                         "required in labels when --plan is given")
    ap.add_argument("--euk-coding-lo", type=float, default=0.30)
    # ceiling derives from fetch's EUK_STRATA quotas, not a chosen
    # aesthetic: cds 0.35 (all coding-labelled) + boundary 0.25
    # (worst case every boundary window is frac>=0.5) = 0.60, plus
    # rest-fill drawing cds/boundary pool leftovers first (~0.02) and
    # organelle seqids (mito ~all-CDS -> all-coding windows, a few %
    # for mito-rich groups like fungi).  Empirically CDS-dense groups
    # legitimately land ~0.65-0.68, so 0.75 keeps headroom while still
    # catching a collapsed-strata / all-coding corpus (~0.9+)
    ap.add_argument("--euk-coding-hi", type=float, default=0.75)
    ap.add_argument("--domain-min-windows", type=int, default=20)
    ap.add_argument("--domain-head-k", type=int, default=512)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    excl_acc = load_exclusions(args.exclude_accessions)
    excl_seq = set(args.exclude_seqids)

    accs_by_group: dict[str, set] = defaultdict(set)
    n_windows = 0
    n_excl_acc_hits = 0
    n_excl_seq_hits = 0
    organelle_windows = 0
    coding_by_group: dict[str, list] = defaultdict(lambda: [0, 0])
    genus_vocab: set[str] = set()
    species_vocab: set[str] = set()
    dom_win: Counter = Counter()
    placeholder_hits: list[str] = []

    with open(args.labels, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            n_windows += 1
            g = row["group"]
            accs_by_group[g].add(row["accession"])
            if (row["accession"] in excl_acc
                    or row["accession"].split(".")[0] in excl_acc):
                n_excl_acc_hits += 1
            if row["seqid"] in excl_seq:
                n_excl_seq_hits += 1
            if row.get("replicon") in ORGANELLE_REPLICONS:
                organelle_windows += 1
            if row.get("genus"):
                genus_vocab.add(row["genus"])
            if row.get("species"):
                species_vocab.add(row["species"])
            if row["coding"] == "coding":
                coding_by_group[g][0] += 1
            if row["coding"] in ("coding", "non-coding"):
                coding_by_group[g][1] += 1
            for d in (row.get("domain_ids") or "").split(","):
                d = d.strip()
                if d:
                    dom_win[d] += 1

    for name in genus_vocab | species_vocab:
        if PLACEHOLDER_RE.search(name):
            placeholder_hits.append(name)
        elif (name in species_vocab
              and SPECIES_CANDIDATUS_RE.search(name)):
            placeholder_hits.append(name)

    checks: list[dict] = []

    def check(name, ok, **detail):
        checks.append({"check": name, "pass": bool(ok), **detail})

    check("no_excluded_accessions", n_excl_acc_hits == 0,
          hits=n_excl_acc_hits,
          excluded_listed=len(excl_acc))
    check("no_excluded_seqids", n_excl_seq_hits == 0,
          hits=n_excl_seq_hits, excluded_seqids=sorted(excl_seq))

    missing_groups = sorted(NCBI_GROUPS - set(accs_by_group))
    check("all_groups_present", not missing_groups,
          missing=missing_groups,
          group_accessions={g: len(a) for g, a
                            in accs_by_group.items()})
    check("organelles_present", organelle_windows > 0,
          organelle_windows=organelle_windows)

    if args.plan:
        plan_by_group: dict[str, set] = defaultdict(set)
        with open(args.plan, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                plan_by_group[row["group"]].add(row["accession"])
        coverage = {}
        under = {}
        for g, planned in plan_by_group.items():
            n = len(accs_by_group.get(g, set()))
            cov = n / len(planned) if planned else 1.0
            coverage[g] = round(cov, 4)
            if cov < args.min_coverage:
                under[g] = {"coverage": round(cov, 4),
                            "have": n, "want": len(planned)}
        check("group_coverage", not under,
              min_coverage=args.min_coverage,
              coverage=coverage, under=under)

    check("no_placeholder_vocab", not placeholder_hits,
          hits=sorted(placeholder_hits)[:50],
          n_hits=len(placeholder_hits))

    euk_share = {}
    euk_bad = {}
    for g in sorted(EUK_GROUPS):
        n_c, n_t = coding_by_group.get(g, [0, 0])
        if n_t == 0:
            continue
        share = n_c / n_t
        euk_share[g] = round(share, 4)
        if not (args.euk_coding_lo <= share <= args.euk_coding_hi):
            euk_bad[g] = round(share, 4)
    check("euk_coding_share", not euk_bad,
          range=[args.euk_coding_lo, args.euk_coding_hi],
          share=euk_share, out_of_range=euk_bad)

    dom_vocab = sum(1 for c in dom_win.values()
                    if c >= args.domain_min_windows)
    check("domain_vocab", dom_vocab >= args.domain_head_k,
          vocab=dom_vocab, min_windows=args.domain_min_windows,
          required=args.domain_head_k)

    ok = all(c["pass"] for c in checks)
    report = {"labels": str(args.labels), "n_windows": n_windows,
              "n_accessions": sum(len(a) for a
                                  in accs_by_group.values()),
              "pass": ok, "checks": checks}
    rep = args.report or args.labels.with_suffix(".qc_report.json")
    rep.write_text(json.dumps(report, indent=2) + "\n")

    for c in checks:
        tag = "PASS" if c["pass"] else "FAIL"
        detail = json.dumps({k: v for k, v in c.items()
                             if k not in ("check", "pass")})
        print(f"[{tag}] {c['check']}: {detail}")
    print(f"audit {'PASS' if ok else 'FAIL'}: "
          f"{n_windows} windows, report -> {rep}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
