#!/usr/bin/env python3
"""Build src/omniphyl/data/pathogen_panel.tsv + .meta.json.

Reproducible generator for the bundled OmniPhyl pathogen & surveillance
panel. Inputs:

  1. BRC Analytics organisms catalog (organisms.json) — species records.
  2. BRC outbreak clade mapping (outbreak-taxonomy-mapping.tsv) +
     outbreaks.json — supraspecific priority clade rows (order/genus/
     family) so divergent or unindexed members of monitored clades are
     evaluated even when species is OOD.
  3. scripts/curated_panel_overrides.tsv — declarative curation rules
     (exclude / reclassify / add); rationale documented per row.

Run from the repository root:

    python3 scripts/build_pathogen_panel.py
    python3 scripts/build_pathogen_panel.py --verify   # sanity assertions

Output rows carry full provenance (`sources` column) and the companion
meta.json records input paths, SHA256 hashes, record counts, per-tier
counts, and per-rationale exclusion counts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_ORGS = Path(
    "/home/danielle/Documents/brc-analytics/brc-analytics/"
    "catalog/output/organisms.json")
DEFAULT_MAP = Path(
    "/home/danielle/Documents/brc-analytics/brc-analytics/"
    "catalog/build/intermediate/outbreak-taxonomy-mapping.tsv")
DEFAULT_OUTBREAKS = Path(
    "/home/danielle/Documents/brc-analytics/brc-analytics/"
    "catalog/output/outbreaks.json")
DEFAULT_OVERRIDES = REPO / "scripts" / "curated_panel_overrides.tsv"
OUT_TSV = REPO / "src" / "omniphyl" / "data" / "pathogen_panel.tsv"
OUT_META = REPO / "src" / "omniphyl" / "data" / "pathogen_panel.meta.json"

TIERS = ("priority", "strict_pathogen", "ag_aquaculture",
         "opportunist_commensal", "vector")
TIER_ORDER = {t: i for i, t in enumerate(TIERS)}
# rank specificity for reclassify precedence (most-specific wins) and
# output sort; taxonomicGroup is broadest of all.
RANK_ORDER = {"taxonomicGroup": 7, "domain": 6, "phylum": 5, "class": 4,
              "order": 3, "family": 2, "genus": 1, "species": 0}
RECLASSIFY_PRECEDENCE = ["taxonomicGroup", "phylum", "class", "order",
                         "family", "genus", "species"]

COLS = ["taxid", "rank", "name", "display_name", "tier", "host_group",
        "brc_priority", "domain", "phylum", "class", "order", "family",
        "genus", "species", "sources"]

# BRC organisms.json serializes missing ranks as the 4-char string
# "None" (and sometimes wraps scalars in single-element lists).
def norm(v) -> str:
    if isinstance(v, list):
        v = v[0] if v else ""
    return "" if v in (None, "", "None") else str(v)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def load_overrides(path: Path) -> dict[str, list[dict]]:
    """Parse curated_panel_overrides.tsv -> {exclude|reclassify|add: [..]}."""
    rules: dict[str, list[dict]] = {"exclude": [], "reclassify": [],
                                    "add": []}
    with open(path) as fh:
        for ln_no, row in enumerate(csv.reader(fh, delimiter="\t"), 1):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "rule_type":
                continue                        # header
            if len(row) != 11:
                raise ValueError(
                    f"{path}:{ln_no}: expected 11 columns, got "
                    f"{len(row)}: {row}")
            (rtype, mrank, mname, taxid, tier, host_group, brc_pri,
             dname, lineage, stag, rationale) = row
            if not mname:
                raise ValueError(f"override row missing match_name: {row}")
            rules.setdefault(rtype, []).append(
                {"match_rank": mrank, "match_name": mname, "taxid": taxid,
                 "tier": tier, "host_group": host_group,
                 "brc_priority": brc_pri, "display_name": dname,
                 "lineage_override": lineage, "source_tag": stag,
                 "rationale": rationale})
    return rules


def lineage_of(rec: dict) -> dict[str, str]:
    """Normalized 7-rank lineage of an organisms.json record."""
    lin = {r: norm(rec.get(f"taxonomicLevel{r.capitalize()}"))
           for r in RANK_ORDER if r != "taxonomicGroup"}
    groups = rec.get("taxonomicGroup") or []
    # All 457 viral records have taxonomicLevelDomain == "None" because
    # NCBI places viruses under taxonomicLevelRealm (e.g. Riboviria);
    # OmniPhyl corpora normalize every viral lineage to domain "Viruses".
    if "Viruses" in groups or norm(rec.get("taxonomicLevelRealm")):
        lin["domain"] = "Viruses"
    return lin


def match_exclude(lin: dict, groups: list[str],
                  rules: list[dict]) -> dict | None:
    """First exclusion rule matching any rank or taxonomicGroup."""
    for rule in rules:
        mr, mn = rule["match_rank"], rule["match_name"]
        if mr == "taxonomicGroup":
            if mn in groups:
                return rule
        elif lin.get(mr, "") == mn:
            return rule
    return None


def match_reclassify(lin: dict, groups: list[str],
                     rules: list[dict]) -> dict | None:
    """Most-specific reclassify rule wins (species > genus > ... >
    taxonomicGroup)."""
    for mr in reversed(RECLASSIFY_PRECEDENCE):
        cands = [r for r in rules if r["match_rank"] == mr]
        for rule in cands:
            mn = rule["match_name"]
            if mr == "taxonomicGroup":
                if mn in groups:
                    return rule
            elif lin.get(mr, "") == mn:
                return rule
    return None


def parse_lineage_override(s: str) -> dict[str, str]:
    """'domain;phylum;class;order;family;genus;species' -> lineage dict."""
    parts = s.split(";")
    if len(parts) != 7:
        raise ValueError(
            f"lineage_override must have 7 ';'-separated ranks "
            f"(domain..species), got {len(parts)}: {s!r}")
    return dict(zip(["domain", "phylum", "class", "order", "family",
                     "genus", "species"], parts))


def build(orgs_path: Path, map_path: Path, outbreaks_path: Path,
          overrides_path: Path) -> tuple[list[dict], dict]:
    orgs = json.loads(orgs_path.read_text())
    outbreaks = json.loads(outbreaks_path.read_text())
    rules = load_overrides(overrides_path)
    outbreak_name = {int(r["taxonomy_id"]): r["name"]
                     for r in outbreaks}
    outbreak_pri = {int(r["taxonomy_id"]): r["priority"]
                    for r in outbreaks}

    rows: list[dict] = []
    excluded: Counter = Counter()
    seen: set[tuple[str, str]] = set()

    # ---- 1. organisms.json -> species-level rows ------------------------
    org_by_rank: dict[tuple[str, str], dict] = {}
    n_in = len(orgs)
    for rec in orgs:
        lin = lineage_of(rec)
        groups = rec.get("taxonomicGroup") or []
        sp = lin["species"]
        if not sp:
            continue                            # unresolved species name
        for rk in ("genus", "family", "order"):
            if lin[rk] and (rk, lin[rk]) not in org_by_rank:
                org_by_rank[(rk, lin[rk])] = lin

        ex = match_exclude(lin, groups, rules["exclude"])
        if ex is not None:
            excluded[ex["rationale"] or ex["match_name"]] += 1
            continue

        taxid = int(rec["ncbiTaxonomyId"])
        brc_pri = norm(rec.get("priority"))
        row = {"taxid": str(taxid), "rank": "species", "name": sp,
               "display_name": norm(rec.get("priorityPathogenName")) or sp,
               "tier": "priority" if brc_pri else "strict_pathogen",
               "host_group": "human", "brc_priority": brc_pri,
               "sources": "brc_catalog"}
        row.update(lin)
        if taxid in outbreak_name:
            row["display_name"] = outbreak_name[taxid]
            row["tier"] = "priority"
            row["sources"] += ",brc_outbreak"
            if not row["brc_priority"]:
                row["brc_priority"] = outbreak_pri.get(taxid, "")

        rc = match_reclassify(lin, groups, rules["reclassify"])
        if rc is not None:
            for k in ("tier", "host_group", "brc_priority"):
                if rc[k]:
                    row[k] = rc[k]
            if rc["display_name"]:
                row["display_name"] = rc["display_name"]
            if rc["source_tag"]:
                row["sources"] += f",{rc['source_tag']}"
        seen.add(("species", sp))
        rows.append(row)

    # ---- 2. outbreak mapping -> supraspecific priority clade rows -------
    with open(map_path) as fh:
        for m in csv.DictReader(fh, delimiter="\t"):
            rk = m["rank"].strip()
            name = m["name"].strip()
            taxid = m["taxonomy_id"].strip()
            if rk in ("species", "species group") or (rk, name) in seen:
                continue                        # species rows already in
            if rk not in ("order", "genus", "family"):
                continue
            # borrow only ancestor ranks <= rk from a representative
            # catalog species; clear deeper ranks so supraspecific
            # clades never inherit an arbitrary child genus/species.
            rep = org_by_rank.get((rk, name), {})
            lin_ranks = ("domain", "phylum", "class", "order",
                         "family", "genus", "species")
            rk_i = lin_ranks.index(rk)
            row = {"taxid": taxid, "rank": rk, "name": name,
                   "display_name": outbreak_name.get(int(taxid), name),
                   "tier": "priority", "host_group": "human",
                   "brc_priority": outbreak_pri.get(int(taxid), ""),
                   **{r: (rep.get(r, "") if i < rk_i else "")
                      for i, r in enumerate(lin_ranks)},
                   "sources": "brc_outbreak"}
            row[rk] = name
            seen.add((rk, name))
            rows.append(row)

    # ---- 3. curated `add` rules (full lineage supplied, no network) -----
    for rule in rules["add"]:
        lin = parse_lineage_override(rule["lineage_override"])
        rk = rule["match_rank"]
        name = lin.get(rk) or rule["match_name"]
        if (rk, name) in seen:
            # entity already cataloged -> apply as a reclassify instead
            for row in rows:
                if row["rank"] == rk and row["name"] == name:
                    if rule["tier"]:
                        row["tier"] = rule["tier"]
                    if rule["display_name"]:
                        row["display_name"] = rule["display_name"]
                    row["sources"] += f",{rule['source_tag']}"
            continue
        seen.add((rk, name))
        rows.append({"taxid": rule["taxid"], "rank": rk, "name": name,
                     "display_name": rule["display_name"] or name,
                     "tier": rule["tier"], "host_group": rule["host_group"],
                     "brc_priority": rule["brc_priority"],
                     "sources": rule["source_tag"] or "curated_add",
                     **lin})

    # ---- sort & stats ---------------------------------------------------
    rows.sort(key=lambda r: (TIER_ORDER[r["tier"]],
                             RANK_ORDER.get(r["rank"], 9), r["name"]))
    tier_counts = Counter(r["tier"] for r in rows)
    tier_rank_counts = Counter(f"{r['tier']}|{r['rank']}" for r in rows)
    meta = {
        "schema_version": "1.0",
        "sources": {
            "brc_organisms": {"path": str(orgs_path),
                              "sha256": sha256(orgs_path),
                              "records": n_in},
            "brc_outbreak_map": {"path": str(map_path),
                                 "sha256": sha256(map_path)},
            "brc_outbreaks": {"path": str(outbreaks_path),
                              "sha256": sha256(outbreaks_path),
                              "records": len(outbreaks)},
            "curated_overrides": {"path": str(overrides_path),
                                  "sha256": sha256(overrides_path),
                                  "rules": sum(len(v)
                                               for v in rules.values())},
        },
        "panel_rows": len(rows),
        "tier_counts": dict(tier_counts),
        "tier_rank_counts": dict(sorted(tier_rank_counts.items())),
        "excluded_summary": dict(sorted(excluded.items())),
    }
    return rows, meta


def write_panel(rows: list[dict], meta: dict,
                tsv_path: Path, meta_path: Path) -> None:
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tsv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t",
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})
    meta["panel_sha256"] = sha256(tsv_path)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def verify(rows: list[dict]) -> None:
    """Sanity assertions required by docs/screen-plan.md section 6."""
    by_name = {(r["rank"], r["name"]): r for r in rows}
    names = {r["name"] for r in rows}

    absent = [s for s in
              ("Mus musculus", "Bos taurus", "Rattus norvegicus",
               "Gallus gallus", "Canis lupus", "Macaca mulatta")
              if s in names]
    assert not absent, f"vertebrate hosts present: {absent}"
    absent = [s for s in
              ("Saccharomyces cerevisiae", "Drosophila melanogaster",
               "Caenorhabditis elegans", "Caenorhabditis briggsae")
              if s in names]
    assert not absent, f"model organisms present: {absent}"
    assert "Human endogenous retrovirus K" not in names
    assert "Brucella anthropi" not in {
        r["name"] for r in rows if r["tier"] == "priority"}
    assert "Brucella ciceri" not in names
    assert "Pleurotus" not in {r["genus"] for r in rows}
    assert "Leuconostoc" not in {r["genus"] for r in rows}
    lin_ranks = ("domain", "phylum", "class", "order", "family",
                 "genus", "species")
    for r in rows:
        assert all(v != "None" for v in r.values()), \
            f"literal 'None' in row: {r}"
        # supraspecific rows must have empty columns below their rank
        rk_i = lin_ranks.index(r["rank"])
        for deeper in lin_ranks[rk_i + 1:]:
            assert r[deeper] == "", \
                f"non-empty deeper rank {deeper} on {r['rank']} {r['name']}: {r}"
        if r["rank"] == "species":
            assert r["species"] == r["name"], f"species col mismatch: {r}"
    viral_like = [r for r in rows
                  if "virus" in r["name"].lower()
                  or r["name"].endswith("viridae")]
    assert all(r["domain"] == "Viruses" for r in viral_like), \
        f"viral row without domain=Viruses: " \
        f"{[r['name'] for r in viral_like if r['domain'] != 'Viruses']}"

    pri = {r["name"] for r in rows if r["tier"] == "priority"}
    for s in ("Mycobacterium tuberculosis", "Betacoronavirus pandemicum",
              "Filoviridae", "Bacillus anthracis", "Yersinia pestis",
              "Vibrio cholerae", "Candidozyma auris",
              "Plasmodium falciparum", "Cryptosporidium parvum"):
        assert s in pri, f"{s} not tier=priority"
    occ = {r["name"] for r in rows
           if r["tier"] == "opportunist_commensal"}
    for s in ("Escherichia coli", "Klebsiella pneumoniae",
              "Staphylococcus aureus", "Candida albicans",
              "Methanobrevibacter smithii"):
        assert s in occ, f"{s} not tier=opportunist_commensal"
    ag = {r["name"] for r in rows if r["tier"] == "ag_aquaculture"}
    for s in ("Puccinia graminis", "Phytophthora infestans",
              "Saprolegnia parasitica"):
        assert s in ag, f"{s} not tier=ag_aquaculture"
    assert any(r["name"].startswith("Fusarium")
               for r in rows if r["tier"] == "ag_aquaculture"), \
        "no Fusarium spp. in ag_aquaculture"
    vec = {r["name"] for r in rows if r["tier"] == "vector"}
    for s in ("Anopheles gambiae", "Aedes aegypti", "Ixodes scapularis"):
        assert s in vec, f"{s} not tier=vector"
    print("verify: all panel sanity assertions passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--brc-organisms", type=Path, default=DEFAULT_ORGS)
    ap.add_argument("--brc-outbreaks-tsv", type=Path, default=DEFAULT_MAP)
    ap.add_argument("--brc-outbreaks-json", type=Path,
                    default=DEFAULT_OUTBREAKS)
    ap.add_argument("--overrides", type=Path, default=DEFAULT_OVERRIDES)
    ap.add_argument("--out", type=Path, default=OUT_TSV)
    ap.add_argument("--meta", type=Path, default=OUT_META)
    ap.add_argument("--verify", action="store_true",
                    help="run sanity assertions on the built panel")
    args = ap.parse_args()

    rows, meta = build(args.brc_organisms, args.brc_outbreaks_tsv,
                       args.brc_outbreaks_json, args.overrides)
    write_panel(rows, meta, args.out, args.meta)
    print(f"wrote {len(rows)} panel rows -> {args.out}")
    print(f"tier counts: {meta['tier_counts']}")
    print(f"excluded: {meta['excluded_summary']}")
    print(f"provenance -> {args.meta}")
    if args.verify:
        verify(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
