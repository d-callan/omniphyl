"""omniphyl screen — pathogen & biosecurity screening.

Shares profile.py's unit construction and streaming Stage-1 inference,
but solves the opposite inference problem: instead of MAP relative
abundance under the training prior (flat_prior_tau = train tau),
screening scores prior-balanced likelihoods (default flat_prior_tau =
0.0) against a curated panel of priority pathogens, plus watched
supraspecific clades for divergent / out-of-vocab relatives
(NOVEL_LINEAGE) and congeneric pathogen complexes (GENUS_COMPLEX).

Outputs: <out>.hits.tsv, <out>.indicators.tsv, <out>.evidence.tsv,
<out>.evidence.fasta, <out>.evidence.pep.fasta, <out>.report.json,
<out>.report.md. See docs/screen-plan.md for the full contract.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .encode import dna_stats_encode
from .model import OmniPhylPredictor, path_scores
from .profile import (CODING_HI, UnitInference, _kmer_ids,
                      build_units, iter_unit_inferences,
                      summarize_unit_function)

TIERS = ("priority", "strict_pathogen", "ag_aquaculture",
         "opportunist_commensal", "vector")
TIER_ORDER = {t: i for i, t in enumerate(TIERS)}
RANK_ORDER = {"order": 0, "family": 1, "genus": 2, "species": 3}
NON_PATHOGEN_TIERS = {"opportunist_commensal", "vector"}

PANEL_PRESETS: dict[str, set[str]] = {
    "priority": {"priority"},
    "human": {"priority", "strict_pathogen", "opportunist_commensal"},
    "surveillance": {"priority", "strict_pathogen", "ag_aquaculture",
                     "opportunist_commensal"},
    "brc-all": set(TIERS),
}
PANEL_COLS = ["taxid", "rank", "name", "display_name", "tier",
              "host_group", "brc_priority", "domain", "phylum", "class",
              "order", "family", "genus", "species", "sources"]

# Empirical calibration on 500 bp windows (src/omniphyl/encode.py):
# balanced ~50% GC DNA: k3 entropy 0.90-0.96, homo_frac < 0.03;
# 82% AT Plasmodium coding DNA: k3 ~ 0.72-0.82, tandem2/3 < 0.05;
# (AT)n/(AAT)n microsats & poly-A/T tails: k3 < 0.35, homo >= 0.15 or
# tandem >= 0.25.
MIN_UNIT_K3_ENTROPY = 0.50
MAX_UNIT_REPEAT_FRAC = 0.30

# A supporting unit counts as an independent locus only if it adds
# >= this many unseen canonical k-mers (~bp of new sequence). Units
# re-covering an already-counted locus -- pileup splitting, near-
# duplicate singletons stranded by the k-mer group caps -- contribute
# ~0 and cannot inflate the locus count.
LOCUS_MIN_NEW_BP = 100

STATUS_ORDER = {"CONFIRMED": 0, "GENUS_COMPLEX": 1, "NOVEL_LINEAGE": 2,
                "PUTATIVE": 3}
HITS_COLS = ["status", "tier", "brc_priority", "host_group", "rank",
             "name", "display_name", "taxid", "n_units", "n_loci",
             "n_reads",
             "supporting_bp", "distinct_bp", "seq_abundance",
             "mean_conf", "max_conf",
             "median_margin", "mean_p_ood_species", "coding_unit_frac",
             "top_domains", "lineage", "notes"]
EVID_COLS = ["hit_name", "hit_status", "hit_tier", "unit", "mode",
             "n_members", "n_windows", "length", "member_bp",
             "evidence_type", "eval_rank", "path_conf", "min_anc_prob",
             "margin_nats", "p_ood_species", "k3_entropy", "coding_prob",
             "coding_status", "frame", "domains"]


# ----------------------------------------------------------------- panel

@dataclass
class PanelEntry:
    """One surveillance target at a single evaluation rank."""
    taxid: str
    rank: str                    # order | family | genus | species
    name: str
    display_name: str
    tier: str
    host_group: str
    brc_priority: str
    lineage: dict[str, str]      # rank -> name ("" when unknown)
    sources: str
    match_status: str = ""       # exact | clade_fallback | uncovered
    cid: int = 0                 # 1-based shifted class id when exact


@dataclass
class WatchedClade:
    """A monitored genus/family/order for GENUS_COMPLEX and NOVEL_LINEAGE."""
    rank: str                    # genus | family | order
    name: str
    cid: int                     # shifted class id at rank
    tier: str = "priority"
    host_group: str = "human"
    brc_priority: str = ""
    taxid: str = ""
    display_name: str = ""
    lineage: dict[str, str] = field(default_factory=dict)
    all_child_species_cids: np.ndarray = field(
        default_factory=lambda: np.zeros(0, np.int64))
    panel_child_species_cids: np.ndarray = field(
        default_factory=lambda: np.zeros(0, np.int64))
    panel_names: list[str] = field(default_factory=list)


@dataclass
class CompiledPanel:
    entries: list[PanelEntry]
    exact_targets: dict          # (rank, cid) -> PanelEntry
    watched_clades: list[WatchedClade]
    coverage: dict


LIN_RANKS = ("domain", "phylum", "class", "order", "family",
             "genus", "species")


def _bundled_panel_path() -> Path:
    try:
        from importlib.resources import files
        return Path(files("omniphyl").joinpath(
            "data/pathogen_panel.tsv"))
    except Exception:
        return (Path(__file__).resolve().parent / "data"
                / "pathogen_panel.tsv")


def _panel_entry(row: dict) -> PanelEntry:
    lin = {r: row.get(r, "") for r in LIN_RANKS}
    return PanelEntry(
        taxid=row.get("taxid", ""), rank=row.get("rank", ""),
        name=row.get("name", ""),
        display_name=row.get("display_name") or row.get("name", ""),
        tier=row.get("tier") or "strict_pathogen",
        host_group=row.get("host_group") or "human",
        brc_priority=row.get("brc_priority", ""), lineage=lin,
        sources=row.get("sources", ""))


def _clone_entry(e: PanelEntry, **overrides) -> PanelEntry:
    d = {"taxid": e.taxid, "rank": e.rank, "name": e.name,
         "display_name": e.display_name, "tier": e.tier,
         "host_group": e.host_group, "brc_priority": e.brc_priority,
         "lineage": dict(e.lineage), "sources": e.sources}
    d.update(overrides)
    return PanelEntry(**d)


def _load_panel_tsv(path: Path) -> list[PanelEntry]:
    with open(path) as fh:
        return [_panel_entry(r)
                for r in csv.DictReader(fh, delimiter="\t")]


def _resolve_custom_target(t: str, vocab: dict | None) -> PanelEntry:
    """CLI/extra target: match deepest available vocab rank."""
    for rank in ("species", "genus", "family", "order", "class",
                 "phylum", "domain"):
        if vocab and rank in vocab and t in vocab[rank]:
            return PanelEntry(
                taxid="", rank=rank, name=t, display_name=t,
                tier="priority", host_group="human", brc_priority="",
                lineage={r: (t if r == rank else "")
                         for r in LIN_RANKS},
                sources="cli_target")
    return PanelEntry(
        taxid="", rank="species", name=t, display_name=t,
        tier="priority", host_group="human", brc_priority="",
        lineage={r: (t if r == "species" else "")
                 for r in LIN_RANKS},
        sources="cli_target")


def load_panel_entries(panel: str = "surveillance",
                       extra_targets: list[str] | None = None,
                       vocab: dict | None = None) -> list[PanelEntry]:
    """Resolve a preset name or TSV path into panel entries."""
    bundled = _load_panel_tsv(_bundled_panel_path())
    if panel in PANEL_PRESETS:
        tiers = PANEL_PRESETS[panel]
        entries = [e for e in bundled
                   if e.tier in tiers
                   and (panel != "human"
                        or e.host_group in {"human", "zoonotic"})]
    else:
        path = Path(panel)
        with open(path) as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        entries = []
        for row in rows:
            e = _panel_entry(row)
            if not e.rank or e.rank not in RANK_ORDER:
                # minimal custom TSV: resolve rank from vocab
                for rk in ("species", "genus", "family", "order"):
                    if vocab and rk in vocab and e.name in vocab[rk]:
                        e.rank = rk
                        break
                else:
                    e.rank = "species"
            if not e.lineage.get(e.rank):
                e.lineage[e.rank] = e.name
            entries.append(e)
    seen = {(e.rank, e.name) for e in entries}
    if extra_targets:
        # bundled panel lookup by name/display_name/taxid first (even
        # when --panel points to a custom TSV)
        lut = {}
        for e in bundled:
            lut.setdefault(e.name, e)
            lut.setdefault(e.display_name, e)
            if e.taxid:
                lut.setdefault(e.taxid, e)
        for t in extra_targets:
            t = t.strip()
            if not t:
                continue
            base = lut.get(t)
            if base is not None:
                src = (base.sources + ",cli_target"
                       if base.sources else "cli_target")
                e = _clone_entry(base, tier="priority", sources=src)
            else:
                e = _resolve_custom_target(t, vocab)
            if (e.rank, e.name) not in seen:
                seen.add((e.rank, e.name))
                entries.append(e)
    return entries


def _backfill_lineage_from_chains(e: PanelEntry,
                                  pred: OmniPhylPredictor) -> None:
    """Populate missing ancestor names on custom/CLI entries using the
    checkpoint's NCBI parent chains when the entry's rank is in-vocab."""
    if (pred.chains is None or e.rank not in pred.cls_targets
            or e.name not in pred.vocab.get(e.rank, {})):
        return
    cid = pred.vocab[e.rank][e.name] + 1
    ri = pred.cls_targets.index(e.rank)
    crow = pred.chains[e.rank][cid]
    for j in range(ri + 1):
        rk = pred.cls_targets[j]
        aid = int(crow[j])
        if aid > 0 and rk in e.lineage and not e.lineage[rk]:
            e.lineage[rk] = pred.id2name[rk].get(aid, "")


def compile_panel(entries: list[PanelEntry],
                  pred: OmniPhylPredictor,
                  include_opportunists: bool = False) -> CompiledPanel:
    """Map panel names onto shifted class ids in the checkpoint vocab.

    vocab[r] maps taxon_name -> 0-based index; logits/pooled_logp/
    chains use 1-based shifted class ids (0 = <unknown> mask).
    """
    inactive_tiers = ({"vector"} if include_opportunists
                      else NON_PATHOGEN_TIERS)
    exact: dict[tuple[str, int], PanelEntry] = {}
    for e in entries:
        _backfill_lineage_from_chains(e, pred)
        v = pred.vocab.get(e.rank, {})
        if e.rank in pred.vocab and e.name in v:
            e.cid = v[e.name] + 1
            e.match_status = "exact"
            exact[(e.rank, e.cid)] = e
        else:
            e.cid = 0
            e.match_status = ""

    # watched clades: explicit supraspecific entries + genus/family
    # ancestors of all active pathogen entries (in- and out-of-vocab)
    watched: dict[tuple[str, str], WatchedClade] = {}

    def _watch(rank: str, name: str, src_entry: PanelEntry):
        if rank not in pred.vocab or name not in pred.vocab[rank]:
            return None
        key = (rank, name)
        wc = watched.get(key)
        rk_i = LIN_RANKS.index(rank) if rank in LIN_RANKS else 6
        anc_lin = {r: (name if r == rank
                       else src_entry.lineage.get(r, "")
                       if i < rk_i else "")
                   for i, r in enumerate(LIN_RANKS)}
        if wc is None:
            is_self = (src_entry.rank == rank
                       and src_entry.name == name)
            wc = WatchedClade(
                rank=rank, name=name,
                cid=pred.vocab[rank][name] + 1,
                tier=src_entry.tier,
                host_group=src_entry.host_group,
                brc_priority=(src_entry.brc_priority
                              if is_self else ""),
                taxid=src_entry.taxid if is_self else "",
                display_name=(src_entry.display_name
                              if is_self else name),
                lineage=anc_lin)
            watched[key] = wc
        else:
            # promote to highest-priority tier among contributing rows
            if TIER_ORDER.get(src_entry.tier, 9) < TIER_ORDER.get(
                    wc.tier, 9):
                wc.tier = src_entry.tier
                wc.host_group = src_entry.host_group
            if src_entry.rank == rank and src_entry.name == name:
                wc.taxid = src_entry.taxid or wc.taxid
                wc.display_name = src_entry.display_name or wc.display_name
                wc.brc_priority = (src_entry.brc_priority
                                   or wc.brc_priority)
            for r, val in anc_lin.items():
                if val and not wc.lineage.get(r):
                    wc.lineage[r] = val
        return wc

    for e in entries:
        if (e.rank in RANK_ORDER and e.rank != "species"
                and e.match_status == "exact"):
            wc = _watch(e.rank, e.name, e)
            if wc and e.name not in wc.panel_names:
                wc.panel_names.append(e.name)
        if e.tier in inactive_tiers:
            continue
        if e.rank == "species":
            for anc_rank in ("genus", "family"):
                anc = e.lineage.get(anc_rank, "")
                if not anc:
                    continue
                wc = _watch(anc_rank, anc, e)
                if wc is not None:
                    if e.name not in wc.panel_names:
                        wc.panel_names.append(e.name)
                    break                    # deepest in-vocab clade wins

    # child species sets from species chains (1-based shifted ids)
    if "species" in pred.cls_targets and pred.chains is not None:
        ch = pred.chains["species"]
        ridx = {t: i for t in pred.cls_targets
                for i, rk in enumerate(pred.cls_targets) if rk == t}
        pset = {e.cid for e in entries
                if e.match_status == "exact"
                and e.rank == "species"
                and e.tier not in inactive_tiers}
        for wc in watched.values():
            j = ridx.get(wc.rank)
            if j is None:
                continue
            col = ch[:, j]
            kids = np.flatnonzero(col == wc.cid)
            wc.all_child_species_cids = kids[kids > 0]
            wc.panel_child_species_cids = np.array(
                sorted(c for c in wc.all_child_species_cids
                       if c in pset), dtype=np.int64)

    # coverage accounting
    watched_names = {(w.rank, w.name) for w in watched.values()}
    n_exact = n_fb = n_uncov = 0
    for e in entries:
        if e.match_status == "exact":
            n_exact += 1
            continue
        fb = any(e.lineage.get(rk, "")
                 and (rk, e.lineage[rk]) in watched_names
                 for rk in ("genus", "family"))
        e.match_status = "clade_fallback" if fb else "uncovered"
        n_fb += fb
        n_uncov += not fb
    coverage = {"total_entries": len(entries), "exact_in_vocab": n_exact,
                "clade_fallback_watched": n_fb, "uncovered": n_uncov,
                "watched_clades_count": len(watched)}
    return CompiledPanel(entries=entries, exact_targets=exact,
                         watched_clades=list(watched.values()),
                         coverage=coverage)


# ---------------------------------------------------------- complexity

def unit_complexity_ok(
        seqs: list[str],
        min_k3_entropy: float = MIN_UNIT_K3_ENTROPY,
        max_repeat_frac: float = MAX_UNIT_REPEAT_FRAC) -> tuple[bool, float]:
    """Complexity gate on the unit's longest sequence.

    AT-rich tandem repeats, poly-A/G tails, and simple microsatellites
    are the primary source of false Plasmodium/Cryptosporidium/viral
    hits in uncleaned shotgun reads; such units are counted and never
    allowed to support a pathogen hit.
    """
    longest = max(seqs, key=len) if seqs else ""
    st = dna_stats_encode(longest)
    k3_ent = float(st[1])
    rep_frac = float(max(st[4], st[5], st[6]))
    return (k3_ent >= min_k3_entropy and rep_frac <= max_repeat_frac,
            k3_ent)


# ------------------------------------------------------------ scoring

@dataclass
class UnitEvidence:
    """One unit's assignment to a target/clade under rules A/B/C."""
    ui: UnitInference
    evidence_type: str           # DIRECT | GENUS_COMPLEX | NOVEL_LINEAGE
    eval_rank: str
    path_conf: float
    min_anc: float
    margin: float
    p_ood_species: float
    k3_entropy: float
    complex_names: str = ""      # tied panel species for GENUS_COMPLEX


def _batch_scores(pred: OmniPhylPredictor,
                  batch: list[UnitInference]) -> dict:
    """Stack pooled_logp for a mini-batch and compute path scores,
    top-2 competitors and argmax ids at every cls rank."""
    B = len(batch)
    lp = {t: torch.from_numpy(
        np.concatenate([u.pooled_logp[t] for u in batch]))
        for t in pred.cls_targets}
    s: dict[str, torch.Tensor] = {}
    if pred.chains is not None:
        for t in pred.cls_targets:
            sc = path_scores(lp, pred.chains[t], pred.cls_targets)
            sc[:, 0] = -1e9
            s[t] = sc
    else:
        s = {t: lp[t].clone() for t in pred.cls_targets}
    top1_id, top1_val, top2_val = {}, {}, {}
    for t in pred.cls_targets:
        ct = lp[t].size(1)
        vals, ids = lp[t][:, 1:].topk(k=min(2, ct - 1), dim=1)
        top1_id[t] = ids[:, 0] + 1
        top1_val[t] = vals[:, 0]
        # single-class rank: no competitor -> margin is trivially met
        top2_val[t] = (vals[:, 1] if vals.size(1) > 1
                       else torch.full((B,), -torch.inf))
    return {"lp": lp, "s": s, "top1_id": top1_id, "top1_val": top1_val,
            "top2_val": top2_val}


def _min_anc(pred: OmniPhylPredictor, lp: dict, b: int, rank: str,
             cid: int) -> float:
    """Weakest resolved ancestor probability along cid's true chain."""
    if pred.chains is None:
        return 1.0
    ri = pred.cls_targets.index(rank)
    if ri == 0:
        return 1.0
    crow = pred.chains[rank][cid]
    minp = 1.0
    for j in range(ri):
        aid = int(crow[j])
        if aid > 0:
            p = float(lp[pred.cls_targets[j]][b, aid].exp())
            minp = min(minp, p)
    return minp


def _margin(bs: dict, t: str, b: int, cid: int) -> float:
    """Top-competitor log-odds margin of cid at rank t on unit b."""
    lp = bs["lp"][t]
    if int(bs["top1_id"][t][b]) == cid:
        comp = float(bs["top2_val"][t][b])
    else:
        comp = float(bs["top1_val"][t][b])
    return float(lp[b, cid]) - comp


def score_units(pred: OmniPhylPredictor, cp: CompiledPanel,
                batch: list[UnitInference],
                unit_conf_tau: float = 0.65, anc_tau: float = 0.25,
                margin_tau: float = 0.50, novel_conf_tau: float = 0.75,
                ood_tau: float = 0.35,
                k3_batch: list[float] | None = None
                ) -> list[tuple[PanelEntry | WatchedClade, UnitEvidence]]:
    """Assign each complexity-passing unit to at most one target.

    Evaluated deepest-first:
      A. DIRECT target match (at species when the checkpoint has a
         species head; supraspecific exact targets also match directly
         when the checkpoint lacks a species head).
      B. GENUS_COMPLEX congeneric rollup across tied pathogen species.
      C. NOVEL_LINEAGE on watched clades (genus -> family -> order)
         when species is OOD or the clade has zero trained species.
    Units that resolve confidently to a known non-panel species in
    vocab["species"] are never rolled up into a supraspecific alert.
    """
    if not batch:
        return []
    bs = _batch_scores(pred, batch)
    out: list[tuple, UnitEvidence] = []
    has_species = "species" in bs["lp"]
    direct_ranks = (["species"] if has_species
                    else [t for t in reversed(pred.cls_targets)
                          if t in RANK_ORDER])
    watch_by_rank: dict[str, list[WatchedClade]] = {}
    for wc in cp.watched_clades:
        watch_by_rank.setdefault(wc.rank, []).append(wc)
    id2sp = pred.id2name.get("species", {})

    for b, ui in enumerate(batch):
        lp = bs["lp"]
        p_ood_sp = ui.p_ood.get("species", 0.0)
        k3 = float(k3_batch[b]) if k3_batch is not None else 0.0
        assigned = False

        # ---- Rule A: DIRECT target match -----------------------------
        for t in direct_ranks:
            cid = int(bs["top1_id"][t][b])
            e = cp.exact_targets.get((t, cid))
            if e is None:
                continue
            conf = float(bs["s"][t][b, cid].exp())
            anc = _min_anc(pred, lp, b, t, cid)
            marg = _margin(bs, t, b, cid)
            if (conf >= unit_conf_tau and anc >= anc_tau
                    and marg >= margin_tau):
                out.append((e, UnitEvidence(
                    ui=ui, evidence_type="DIRECT", eval_rank=t,
                    path_conf=conf, min_anc=anc, margin=marg,
                    p_ood_species=p_ood_sp, k3_entropy=k3)))
                assigned = True
                break                          # deepest match wins

        # Benign known-species guard: if the unit resolves confidently
        # to a non-panel species in vocab["species"] (and species is not
        # OOD), it belongs to a known non-target organism (e.g. soil
        # B. cereus or a benign picornavirus) and must not roll up into
        # a supraspecific genus/family/order pathogen alert.
        if not assigned and has_species:
            sp_top = int(bs["top1_id"]["species"][b])
            if ("species", sp_top) not in cp.exact_targets:
                sp_conf = float(bs["s"]["species"][b, sp_top].exp())
                sp_anc = _min_anc(pred, lp, b, "species", sp_top)
                sp_marg = _margin(bs, "species", b, sp_top)
                if (sp_conf >= unit_conf_tau and sp_anc >= anc_tau
                        and sp_marg >= margin_tau
                        and p_ood_sp < ood_tau):
                    continue

        # ---- Rule B: GENUS_COMPLEX congeneric rollup ------------------
        if not assigned and has_species and "genus" in lp:
            for wc in watch_by_rank.get("genus", []):
                if int(bs["top1_id"]["genus"][b]) != wc.cid:
                    continue
                conf = float(bs["s"]["genus"][b, wc.cid].exp())
                anc = _min_anc(pred, lp, b, "genus", wc.cid)
                marg = _margin(bs, "genus", b, wc.cid)
                if not (conf >= unit_conf_tau and anc >= anc_tau
                        and marg >= margin_tau
                        and len(wc.panel_child_species_cids) >= 1):
                    continue
                sp_lp = lp["species"][b]
                pcids = torch.from_numpy(wc.panel_child_species_cids)
                kids = torch.from_numpy(wc.all_child_species_cids)
                p_probs = sp_lp[pcids].exp()
                panel_mass = float(p_probs.sum())
                all_mass = (float(sp_lp[kids].exp().sum())
                            if len(kids) else panel_mass)
                benign_mass = max(0.0, all_mass - panel_mass)
                frac = panel_mass / max(panel_mass + benign_mass, 1e-9)
                if (panel_mass >= unit_conf_tau and frac >= 0.80
                        and p_ood_sp < ood_tau):
                    order_idx = torch.argsort(-p_probs)[:2].tolist()
                    tied = [id2sp.get(int(pcids[i]), "")
                            for i in order_idx]
                    tied = [nm for nm in tied if nm]
                    out.append((wc, UnitEvidence(
                        ui=ui, evidence_type="GENUS_COMPLEX",
                        eval_rank="genus", path_conf=conf,
                        min_anc=anc, margin=marg,
                        p_ood_species=p_ood_sp, k3_entropy=k3,
                        complex_names=",".join(tied))))
                    assigned = True
                    break

        # ---- Rule C: NOVEL_LINEAGE (genus -> family -> order) ---------
        if not assigned:
            for rank in ("genus", "family", "order"):
                if rank not in lp:
                    continue
                top_cid = int(bs["top1_id"][rank][b])
                for wc in watch_by_rank.get(rank, []):
                    if wc.cid != top_cid:
                        continue
                    conf = float(bs["s"][rank][b, wc.cid].exp())
                    anc = _min_anc(pred, lp, b, rank, wc.cid)
                    marg = _margin(bs, rank, b, wc.cid)
                    no_children = (not has_species
                                   or len(wc.all_child_species_cids) == 0)
                    if (conf >= novel_conf_tau and anc >= anc_tau
                            and marg >= margin_tau
                            and (p_ood_sp >= ood_tau or no_children)):
                        out.append((wc, UnitEvidence(
                            ui=ui, evidence_type="NOVEL_LINEAGE",
                            eval_rank=rank, path_conf=conf,
                            min_anc=anc, margin=marg,
                            p_ood_species=p_ood_sp, k3_entropy=k3)))
                        assigned = True
                        break
                if assigned:
                    break
    return out


# -------------------------------------------------------- aggregation

def _lineage_str(e_or_w) -> str:
    lin = getattr(e_or_w, "lineage", None) or {}
    if lin and any(lin.values()):
        return ";".join(lin.get(r, "") or "?" for r in LIN_RANKS)
    return f"{e_or_w.rank}:{e_or_w.name}"


def aggregate_hits(assignments: list[tuple], mode: str,
                   weight_of, min_confirm_units: int = 3,
                   min_confirm_bp: int = 450,
                   min_confirm_contig_bp: int = 1500,
                   putative_conf_tau: float = 0.80,
                   putative_margin_tau: float = 1.00) -> tuple[list[dict], list[dict]]:
    """Group per-unit assignments per target -> sample-level hits.

    Breadth, not multiplicity: supporting_bp sums (possibly redundant)
    member bp, but CONFIRMED is decided on distinct_bp -- the union of
    canonical k-mers across supporting unit seqs -- and n_loci, the
    count of units contributing >= LOCUS_MIN_NEW_BP unseen k-mers
    (greedy, largest first). A deep pileup on one locus therefore
    stays PUTATIVE however it is cut into units, while >=
    min_confirm_units independent loci totaling >= min_confirm_bp of
    distinct sequence, or >= min_confirm_contig_bp distinct overall
    (the single-broad-unit case, mirroring the contig rule), confirm.
    Verdicts are thus independent of clustering granularity: capped or
    uncapped clusters, whole or shredded into singletons, cannot
    create or destroy breadth. Below the floor a hit may still be
    emitted as PUTATIVE when its best unit is highly specific
    (max_conf >= putative_conf_tau AND median_margin >=
    putative_margin_tau); otherwise it is dropped as sub-threshold
    noise. GENUS_COMPLEX / NOVEL_LINEAGE clade hits use the same floor
    but require max_conf >= 0.85 and >= 2 loci instead.
    """
    groups: dict[tuple, list] = {}
    for key, ev in assignments:
        groups.setdefault((type(key).__name__, getattr(key, "rank", ""),
                           getattr(key, "name", "")), []).append((key, ev))

    hits: list[dict] = []
    total_w = sum(weight_of.values()) or 1.0
    for (_k, name_grp) in groups.items():
        evs = [ev for _key, ev in name_grp]
        target = name_grp[0][0]
        etype = evs[0].evidence_type
        n_units = len(evs)
        bp = sum(ev.ui.bp for ev in evs)
        confs = [ev.path_conf for ev in evs]
        margins = [ev.margin for ev in evs]
        max_conf = max(confs)
        med_margin = float(np.median(margins))

        # distinct sequence breadth + independent-locus count: units
        # are added greedily, largest first; a unit only counts as a
        # new locus if it contributes >= LOCUS_MIN_NEW_BP previously
        # unseen canonical k-mers, so pileup-derived duplicates add ~0
        distinct_km: set = set()
        n_loci = 0
        for ev in sorted(evs, key=lambda e: -e.ui.bp):
            new = 0
            for sq in ev.ui.seqs:
                for kid in _kmer_ids(sq).tolist():
                    if kid not in distinct_km:
                        distinct_km.add(kid)
                        new += 1
            if new >= LOCUS_MIN_NEW_BP:
                n_loci += 1
        distinct_bp = len(distinct_km) + 20 if distinct_km else 0

        contig_ok = (mode == "contig" and
                     (n_units >= min_confirm_units
                      or bp >= min_confirm_contig_bp))
        locus_ok = (
            n_loci >= min_confirm_units
            and distinct_bp >= min_confirm_bp) \
            or distinct_bp >= min_confirm_contig_bp
        confirmed = contig_ok or (mode != "contig" and locus_ok)

        if etype in ("GENUS_COMPLEX", "NOVEL_LINEAGE"):
            if not confirmed:
                if max_conf >= 0.85 and n_loci >= 2:
                    status = etype
                else:
                    continue                 # clade trace = no alarm
            else:
                status = etype
        elif confirmed:
            status = "CONFIRMED"
        elif max_conf >= putative_conf_tau and med_margin >= putative_margin_tau:
            status = "PUTATIVE"
        else:
            continue                           # sub-threshold noise

        n_reads = sum(len(ev.ui.members) for ev in evs)
        w = sum(weight_of.get(ev.ui.unit_id, 0.0) for ev in evs)
        n_coding = sum(1 for ev in evs
                       if ev.ui.coding_prob >= CODING_HI)
        doms = Counter()
        for ev in evs:
            doms.update(getattr(ev.ui, "_domains", []) or [])
        notes = ""
        if etype == "GENUS_COMPLEX":
            sp_counts = Counter(
                nm for ev in evs
                for nm in ev.complex_names.split(",") if nm)
            top_sp = [nm for nm, _ in sp_counts.most_common(2)]
            notes = f"complex:{','.join(top_sp)}"
        elif etype == "NOVEL_LINEAGE":
            names = ", ".join(target.panel_names[:3])
            notes = (f"novel_or_oov_under:{target.name}"
                     + (f" (watched: {names})" if names else ""))
        hits.append({
            "status": status,
            "tier": getattr(target, "tier", "priority"),
            "brc_priority": getattr(target, "brc_priority", ""),
            "host_group": getattr(target, "host_group", ""),
            "rank": getattr(target, "rank", evs[0].eval_rank),
            "name": getattr(target, "name", ""),
            "display_name": getattr(target, "display_name",
                                    getattr(target, "name", "")),
            "taxid": getattr(target, "taxid", ""),
            "n_units": n_units,
            "n_loci": n_loci,
            "n_reads": n_reads if mode != "contig" else "",
            "supporting_bp": bp,
            "distinct_bp": distinct_bp,
            "seq_abundance": round(w / total_w, 6),
            "mean_conf": round(float(np.mean(confs)), 4),
            "max_conf": round(max_conf, 4),
            "median_margin": round(med_margin, 4),
            "mean_p_ood_species": round(
                float(np.mean([ev.p_ood_species for ev in evs])), 4),
            "coding_unit_frac": round(n_coding / n_units, 4),
            "top_domains": ",".join(d for d, _ in doms.most_common(5)),
            "lineage": _lineage_str(target),
            "notes": notes,
            "_target": target, "_evs": evs,
        })
    return hits, []


# ------------------------------------------------------------- writers

def _write_hits_tsv(path: Path, hits: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(HITS_COLS)
        for h in hits:
            w.writerow([h.get(c, "") for c in HITS_COLS])


def _write_evidence(path: Path, hits: list[dict], mode: str,
                    func_summaries: dict) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(EVID_COLS)
        for h in hits:
            for ev in h["_evs"]:
                ui = ev.ui
                fs = func_summaries.get(ui.unit_id, {})
                w.writerow([
                    h["name"], h["status"], h["tier"], ui.unit_id,
                    mode, len(ui.members), ui.n_windows,
                    max((len(s) for s in ui.seqs), default=0), ui.bp,
                    ev.evidence_type, ev.eval_rank,
                    round(ev.path_conf, 4), round(ev.min_anc, 4),
                    round(ev.margin, 4), round(ev.p_ood_species, 4),
                    round(ev.k3_entropy, 4), round(ui.coding_prob, 4),
                    fs.get("coding_status", ""), fs.get("frame", ""),
                    ",".join(fs.get("domains", []))])


def _write_fastas(nuc_path: Path, pep_path: Path, hits: list[dict],
                  max_evidence_seqs: int, func_summaries: dict) -> None:
    with open(nuc_path, "w") as nf, open(pep_path, "w") as pf:
        for h in hits:
            evs = sorted(h["_evs"], key=lambda e: -e.path_conf)
            if max_evidence_seqs > 0:
                evs = evs[:max_evidence_seqs]
            for ev in evs:
                ui = ev.ui
                fs = func_summaries.get(ui.unit_id, {})
                hdr = (f">{ui.unit_id} target=\"{h['name']}\" "
                       f"status={h['status']} tier={h['tier']} "
                       f"conf={ev.path_conf:.3f} margin={ev.margin:.3f} "
                       f"reads={len(ui.members)} "
                       f"frame={fs.get('frame', 'none')} "
                       f"domains={','.join(fs.get('domains', []))}")
                seq = max(ui.seqs, key=len) if ui.seqs else ""
                nf.write(f"{hdr}\n{seq}\n")
                if fs.get("pep"):
                    pf.write(f"{hdr}\n{fs['pep']}\n")


def _alert_level(hits: list[dict]) -> str:
    st_by_tier = [(h["status"], h["tier"]) for h in hits]
    strong = {"CONFIRMED", "GENUS_COMPLEX", "NOVEL_LINEAGE"}
    if any(s in strong and t == "priority" for s, t in st_by_tier):
        return "CRITICAL"
    if any(s in strong for s, t in st_by_tier
           if t in {"strict_pathogen", "ag_aquaculture"}) or \
       any(s == "PUTATIVE" and t == "priority" for s, t in st_by_tier):
        return "ELEVATED"
    if hits:
        return "TRACE"
    return "CLEAR"


def _write_report_md(path: Path, report: dict) -> None:
    s = report["sample"]
    cov = report["panel_coverage"]
    lines = [
        "# OmniPhyl Screen Report",
        "",
        f"**Alert level:** {report['alert_level']}",
        "",
        "## Sample",
        "",
        f"- Mode: `{s['mode']}`; raw records: {s['n_raw_records']:,}; "
        f"raw bp: {s['raw_bp']:,}",
        f"- Host-filtered: {s['host_filtered_records']} records "
        f"({s['host_fraction_records']} fraction)",
        f"- Units: {s['n_units']:,} ({s['n_windows']:,} windows); "
        f"low-complexity units excluded: {s['n_low_complexity_units']:,}",
        "",
        "## Panel coverage",
        "",
        f"- Panel: `{cov['panel']}`; entries: {cov['total_entries']} "
        f"(exact in vocab: {cov['exact_in_vocab']}, clade fallback "
        f"watched: {cov['clade_fallback_watched']}, uncovered: "
        f"{cov['uncovered']})",
        f"- Watched clades: {cov['watched_clades_count']}; "
        f"flat_prior_tau: {cov['flat_prior_tau']}",
        "",
        "## Hits",
        "",
        f"- Total: {report['counts']['n_hits_total']} "
        f"(by status: {report['counts']['by_status']}; "
        f"indicators: {report['counts']['n_indicators']})",
        "",
    ]
    for h in report["hits"]:
        lines.append(
            f"- **{h['status']}** `{h['tier']}` {h['display_name']} "
            f"({h['rank']} {h['name']}): {h['n_units']} units, "
            f"{h['supporting_bp']} bp, max conf {h['max_conf']}, "
            f"median margin {h['median_margin']}"
            + (f" — {h['notes']}" if h["notes"] else ""))
    if report["indicators"]:
        lines += ["", "## Background indicators", ""]
        for h in report["indicators"]:
            lines.append(f"- {h['display_name']} ({h['name']}): "
                         f"{h['n_units']} units")
    path.write_text("\n".join(lines) + "\n")


# -------------------------------------------------------------- driver

def run_screen(model_path, inputs, out_prefix: Path,
               panel: str = "surveillance", extra_targets=None,
               include_opportunists: bool = False,
               mode: str = "auto", reads2=None,
               window: int = 500, stride: int = 250,
               batch_size: int = 256, device: str = "auto",
               flat_prior_tau: float | None = None,
               anc_tau: float = 0.25,
               cluster_k: int = 21, cluster_min_shared: int = 2,
               cluster_max_kmer_freq: float = 0.10,
               cluster_max_reads: int = 100_000, min_overlap: int = 30,
               pack_below: int = 300, pool_reads: bool = False,
               host_filter=None, host_min_contain: float = 0.5,
               read_block: int = 500_000,
               unit_conf_tau: float = 0.65, margin_tau: float = 0.50,
               novel_conf_tau: float = 0.75, ood_tau: float = 0.35,
               min_confirm_units: int = 3, min_confirm_bp: int = 450,
               min_confirm_contig_bp: int = 1500,
               putative_conf_tau: float = 0.80,
               putative_margin_tau: float = 1.00,
               min_k3_entropy: float = MIN_UNIT_K3_ENTROPY,
               max_repeat_frac: float = MAX_UNIT_REPEAT_FRAC,
               max_evidence_seqs: int = 200,
               domain_threshold: float = 0.5,
               verbose: bool = True) -> dict:
    """Run pathogen screening; writes all outputs; returns report dict."""
    out_prefix = Path(out_prefix)
    tau = 0.0 if flat_prior_tau is None else flat_prior_tau
    pred = OmniPhylPredictor(model_path, device=device,
                             flat_prior_tau=tau, verbose=verbose)

    entries = load_panel_entries(panel, extra_targets,
                                 vocab=pred.vocab)
    cp = compile_panel(entries, pred,
                       include_opportunists=include_opportunists)
    if verbose:
        cov = cp.coverage
        print(f"omniphyl screen: panel '{panel}' — {cov['total_entries']}"
              f" targets ({cov['exact_in_vocab']} exact, "
              f"{cov['clade_fallback_watched']} clade-fallback, "
              f"{cov['uncovered']} uncovered); "
              f"{cov['watched_clades_count']} watched clades")

    units, stats = build_units(
        inputs, mode=mode, reads2=reads2, window=window, stride=stride,
        cluster_k=cluster_k, cluster_min_shared=cluster_min_shared,
        cluster_max_kmer_freq=cluster_max_kmer_freq,
        cluster_max_reads=cluster_max_reads, min_overlap=min_overlap,
        pack_below=pack_below, pool_reads=pool_reads,
        read_block=read_block, host_filter=host_filter, host_min_contain=host_min_contain,
        verbose=verbose)
    mode = stats.mode
    if verbose:
        print(f"omniphyl screen [{mode}]: {stats.n_units} units, "
              f"{stats.n_windows:,} model inputs")

    # abundance weights (same convention as profile: cov-weighted bp
    # for contigs, member reads otherwise)
    weight_of = {}
    for u in units:
        weight_of[u["id"]] = (u["bp"] * max(u["cov"] or 1.0, 1e-9)
                              if mode == "contig"
                              else float(len(u["members"])))

    assignments: list[tuple] = []
    n_low_cx = 0
    pending: list[UnitInference] = []
    pending_k3: list[float] = []

    def _flush_pending():
        if not pending:
            return
        assignments.extend(score_units(
            pred, cp, pending, unit_conf_tau=unit_conf_tau,
            anc_tau=anc_tau, margin_tau=margin_tau,
            novel_conf_tau=novel_conf_tau, ood_tau=ood_tau,
            k3_batch=pending_k3))
        # pooled_logp holds [1, C_species] per unit; release now that
        # taxonomic scoring is complete so memory stays O(hits) only.
        for u_done in pending:
            u_done.pooled_logp = {}
        pending.clear()
        pending_k3.clear()

    for ui in iter_unit_inferences(pred, units, batch_size=batch_size,
                                   verbose=verbose,
                                   progress_label="screen"):
        ok, k3 = unit_complexity_ok(ui.seqs, min_k3_entropy,
                                    max_repeat_frac)
        if not ok:
            ui.pooled_logp = {}
            n_low_cx += 1
            continue
        pending.append(ui)
        pending_k3.append(k3)
        if len(pending) >= 1024:
            _flush_pending()
    _flush_pending()

    # summarize coding status / frame / domains on evidence units only
    id2dom = {i: d for d, i in pred.domain_vocab.items()}
    func_summaries: dict[str, dict] = {}
    for _t, ev in assignments:
        if ev.ui.unit_id not in func_summaries:
            fs = summarize_unit_function(
                ev.ui, pred, domain_threshold=domain_threshold,
                id2dom=id2dom)
            func_summaries[ev.ui.unit_id] = fs
            ev.ui._domains = fs["domains"]

    hits, _ = aggregate_hits(
        assignments, mode, weight_of,
        min_confirm_units=min_confirm_units,
        min_confirm_bp=min_confirm_bp,
        min_confirm_contig_bp=min_confirm_contig_bp,
        putative_conf_tau=putative_conf_tau,
        putative_margin_tau=putative_margin_tau)

    hit_rows, ind_rows = [], []
    for h in hits:
        (hit_rows if include_opportunists
         or h["tier"] != "opportunist_commensal"
         else ind_rows).append(h)
    sort_key = lambda h: (STATUS_ORDER.get(h["status"], 9),
                          TIER_ORDER.get(h["tier"], 9), -h["n_units"],
                          -h["mean_conf"])
    hit_rows.sort(key=sort_key)
    ind_rows.sort(key=sort_key)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pref = str(out_prefix)
    _write_hits_tsv(Path(pref + ".hits.tsv"), hit_rows)
    _write_indicators = Path(pref + ".indicators.tsv")
    _write_hits_tsv(_write_indicators, ind_rows)
    _write_evidence(Path(pref + ".evidence.tsv"), hit_rows,
                    mode, func_summaries)
    _write_fastas(Path(pref + ".evidence.fasta"),
                  Path(pref + ".evidence.pep.fasta"),
                  hit_rows, max_evidence_seqs, func_summaries)

    by_status = Counter(h["status"] for h in hit_rows)
    by_tier = Counter(h["tier"] for h in hit_rows)
    report = {
        "alert_level": _alert_level(hit_rows),
        "sample": {
            "mode": mode, "n_raw_records": stats.n_raw_records,
            "raw_bp": stats.raw_bp,
            "host_filtered_records": stats.n_host_dropped,
            "host_fraction_records": round(
                stats.n_host_dropped / max(stats.n_raw_records, 1), 4),
            "n_units": stats.n_units, "n_windows": stats.n_windows,
            "retained_reads": stats.retained_reads,
            "retained_bp": stats.retained_bp,
            "n_low_complexity_units": n_low_cx,
        },
        "panel_coverage": {
            "panel": str(panel),
            "flat_prior_tau": tau,
            **cp.coverage,
        },
        "counts": {
            "n_hits_total": len(hit_rows),
            "by_status": dict(by_status),
            "by_tier": dict(by_tier),
            "n_indicators": len(ind_rows),
        },
        "hits": [{c: h.get(c, "") for c in HITS_COLS}
                 for h in hit_rows],
        "indicators": [{c: h.get(c, "") for c in HITS_COLS}
                       for h in ind_rows],
    }
    Path(pref + ".report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    _write_report_md(Path(pref + ".report.md"), report)
    if verbose:
        print(f"omniphyl screen: {report['alert_level']} — "
              f"{len(hit_rows)} hits, {len(ind_rows)} indicators -> "
              f"{pref}.*")
    return report
