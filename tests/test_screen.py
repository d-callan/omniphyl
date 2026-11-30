#!/usr/bin/env python3
"""Screening tests for src/omniphyl/screen.py + shared profile refactor.

Covers the 8 invariants of docs/screen-plan.md section 6:
  1. panel integrity & presets
  2. profile.py refactor parity + streaming acc eviction + dynamic
     pool_chunk
  3. rare spike-in CONFIRMED / PUTATIVE / suppressed-trace
  4. benign sibling decoy rejection (margin gate)
  5. GENUS_COMPLEX congeneric rescue
  6. NOVEL_LINEAGE divergent / OOV-relative detection
  7. low-complexity AT-repeat artifact rejection
  8. opportunist routing to indicators.tsv + CLI end-to-end

Deterministic logits are injected by patching
``OmniPhylPredictor.predict_sequences`` on the predictor instance —
the marker sequence decides the fabricated per-rank log-probs. This
exercises the entire real pipeline (unit construction, chunked pooling,
renormalization, path scores, margins, rules A/B/C, aggregation,
writers, CLI dispatch) with zero training and zero network.

Run: python3 -m pytest tests/test_screen.py
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from omniphyl.model import (  # noqa: E402
    BatchPredictions, OmniPhyl, OmniPhylPredictor, build_flat_priors)
from omniphyl.profile import build_units, iter_unit_inferences, run_profile  # noqa: E402
from omniphyl.screen import (  # noqa: E402
    MIN_UNIT_K3_ENTROPY, MAX_UNIT_REPEAT_FRAC, PANEL_PRESETS,
    load_panel_entries, compile_panel, score_units, unit_complexity_ok,
    aggregate_hits, run_screen)


# ------------------------------------------------- synthetic checkpoint

VOCAB = {
    "domain": {"Bacteria": 0, "Viruses": 1, "Eukaryota": 2},
    "phylum": {"Firmicutes": 0, "Negarnaviricota": 1, "Ascomycota": 2},
    "class": {"Bacilli": 0, "Monjiviricetes": 1, "Sordariomycetes": 2},
    "order": {"Bacillales": 0, "Mononegavirales": 1,
              "Hyphymicrobiales": 2, "Enterobacterales": 3,
              "Hypocreales": 4},
    "family": {"Bacillaceae": 0, "Filoviridae": 1,
               "Brucellaceae": 2, "Enterobacteriaceae": 3,
               "Nectriaceae": 4},
    "genus": {"Bacillus": 0, "Orthoebolavirus": 1,
              "Brucella": 2, "Escherichia": 3, "Fusarium": 4,
              "Cuevavirus": 5},
    "species": {"Bacillus anthracis": 0, "Bacillus cereus": 1,
                "Orthoebolavirus zairense": 2,
                "Brucella abortus": 3, "Brucella melitensis": 4,
                "Escherichia coli": 5, "Bacillus subtilis": 6,
                "Brucella suis": 7, "Fusarium graminearum": 8,
                "Fusarium oxysporum": 9, "Cuevavirus lloense": 10},
}
# parent_of[t][cid] = 1-based parent class id at the shallower rank
PARENT_OF = {
    "domain": [0, 0, 0, 0],
    "phylum": [0, 1, 2, 3],
    "class": [0, 1, 2, 3],
    "order": [0, 1, 2, 1, 1, 3],
    "family": [0, 1, 2, 3, 4, 5],
    "genus": [0, 1, 2, 3, 4, 5, 2],
    "species": [0, 1, 1, 2, 3, 3, 4, 1, 3, 5, 5, 6],
}
CLS_RANKS = ["domain", "phylum", "class", "order", "family", "genus",
             "species"]

PANEL_TSV = "\t".join(
    ["taxid", "rank", "name", "display_name", "tier", "host_group",
     "brc_priority", "domain", "phylum", "class", "order", "family",
     "genus", "species", "sources"]) + "\n" + "\n".join([
        "\t".join(r) for r in [
            ["1", "species", "Bacillus anthracis", "Anthrax",
             "priority", "zoonotic", "", "Bacteria", "Firmicutes",
             "Bacilli", "Bacillales", "Bacillaceae", "Bacillus",
             "Bacillus anthracis", "test"],
            ["2", "species", "Brucella abortus", "Brucellosis",
             "priority", "zoonotic", "", "Bacteria", "Firmicutes",
             "Bacilli", "Hyphymicrobiales", "Brucellaceae", "Brucella",
             "Brucella abortus", "test"],
            ["3", "species", "Brucella melitensis", "Brucellosis",
             "priority", "zoonotic", "", "Bacteria", "Firmicutes",
             "Bacilli", "Hyphymicrobiales", "Brucellaceae", "Brucella",
             "Brucella melitensis", "test"],
            ["8", "species", "Brucella suis", "Brucellosis",
             "priority", "zoonotic", "", "Bacteria", "Firmicutes",
             "Bacilli", "Hyphymicrobiales", "Brucellaceae", "Brucella",
             "Brucella suis", "test"],
            ["4", "species", "Escherichia coli", "E. coli",
             "opportunist_commensal", "human", "", "Bacteria",
             "Firmicutes", "Bacilli", "Enterobacterales",
             "Enterobacteriaceae", "Escherichia", "Escherichia coli",
             "test"],
            ["5", "species", "Orthoebolavirus zairense", "Ebola virus",
             "priority", "human", "CRITICAL", "Viruses",
             "Negarnaviricota", "Monjiviricetes", "Mononegavirales",
             "Filoviridae", "Orthoebolavirus",
             "Orthoebolavirus zairense", "test"],
            # family-level priority outbreak target present alongside
            # species targets (matches real bundled pathogen_panel.tsv)
            ["6", "family", "Filoviridae", "Filoviridae",
             "priority", "human", "CRITICAL", "Viruses",
             "Negarnaviricota", "Monjiviricetes", "Mononegavirales",
             "Filoviridae", "", "", "test"],
            # clade_fallback: species absent from checkpoint vocab but
            # its genus/family is watched
            ["7", "species", "Orthoebolavirus novum", "novel ebolavirus",
             "priority", "human", "", "Viruses", "Negarnaviricota",
             "Monjiviricetes", "Mononegavirales", "Filoviridae",
             "Orthoebolavirus", "Orthoebolavirus novum", "test"],
            # ag_aquaculture plant pathogens for non-priority complex test
            ["9", "species", "Fusarium graminearum", "Wheat head blight",
             "ag_aquaculture", "plant", "", "Eukaryota", "Ascomycota",
             "Sordariomycetes", "Hypocreales", "Nectriaceae",
             "Fusarium", "Fusarium graminearum", "test"],
            ["10", "species", "Fusarium oxysporum", "Fusarium wilt",
             "ag_aquaculture", "plant", "", "Eukaryota", "Ascomycota",
             "Sordariomycetes", "Hypocreales", "Nectriaceae",
             "Fusarium", "Fusarium oxysporum", "test"],
        ]]) + "\n"


def _mk_ckpt(tmp: Path) -> Path:
    """Tiny flat-head checkpoint over the synthetic vocab + parent map."""
    targets = CLS_RANKS + ["coding_frac", "boundary", "offset"]
    n_classes = {t: len(VOCAB[t]) + 1 for t in VOCAB}
    n_classes.update({t: 1 for t in targets if t not in n_classes})
    log_prior = {t: [0.0] * (len(VOCAB[t]) + 1) for t in VOCAB}
    meta = {"f": {"domain": "Bacteria", "phylum": "Firmicutes",
                  "class": "Bacilli"}}
    flat_lp = {t: v.tolist() for t, v in
               build_flat_priors(meta, VOCAB, list(VOCAB)).items()}
    m = OmniPhyl(n_classes, width=8, cin=1, backbone="resnet",
                 side=8, targets=targets, head="flat")
    ckpt = {"model": m.state_dict(), "vocab": VOCAB, "k": 3,
            "targets": targets,
            "tree": {"parent_of": PARENT_OF, "log_prior": log_prior},
            "flat_log_prior": flat_lp,
            "args": {"width": 8, "backbone": "resnet",
                     "pos_channels": False, "k": 3, "head": "flat",
                     "aux": "", "flat_prior_tau": 0.0,
                     "prior_tau": 1.0}}
    path = tmp / "toy_screen.pt"
    torch.save(ckpt, path)
    return path


def _mk_panel(tmp: Path) -> Path:
    p = tmp / "panel.tsv"
    p.write_text(PANEL_TSV)
    return p


def _logp_vec(rank: str, probs: dict[str, float]) -> np.ndarray:
    """[1, C_rank] log-probs: probs maps class name -> probability."""
    c = len(VOCAB[rank]) + 1
    v = np.full((1, c), np.log(1e-9), np.float32)
    v[0, 0] = np.log(1e-3)
    rest = 1.0 - sum(probs.values())
    for name, p in probs.items():
        v[0, VOCAB[rank][name] + 1] = np.log(max(p, 1e-9))
    # scatter leftover mass over unlisted classes so softmax is valid
    n_other = c - 1 - len(probs)
    if n_other > 0 and rest > 0:
        for cid in range(1, c):
            if v[0, cid] <= np.log(1e-9) + 1e-9:
                v[0, cid] = np.log(rest / n_other)
    return v


def _fabricate(seq: str) -> tuple[dict, dict]:
    """Marker-driven per-rank probs + p_ood for one sequence.

    Markers (12-mers; unique enough to never appear in random
      TGGCATAGCCTA -> strong Bacillus anthracis
      GATCGATTACGG -> weak-margin anthracis (margin ~0.15)
      AGCGTTAGCGTA -> Bacillus cereus decoy (margin < 0)
      CGTTAGCTAGCC -> Brucella abortus/melitensis 50/50
      TAGCGCTTATGC -> high Filoviridae/Orthoebolavirus, species OOD
      CGATGCTAGTCA -> Escherichia coli indicator
      else  -> Bacillus subtilis background (non-panel)
    """
    lp: dict[str, np.ndarray] = {}
    ood = {t: 0.05 for t in CLS_RANKS}
    if "GATCGATTACGG" in seq:
        # anthracis barely leads cereus: margin = log(0.40/0.34) ~ 0.16
        lp["species"] = _logp_vec("species",
                                  {"Bacillus anthracis": 0.40,
                                   "Bacillus cereus": 0.34})
        lp["domain"] = _logp_vec("domain", {"Bacteria": 0.95})
        lp["phylum"] = _logp_vec("phylum", {"Firmicutes": 0.95})
        lp["class"] = _logp_vec("class", {"Bacilli": 0.95})
        lp["order"] = _logp_vec("order", {"Bacillales": 0.95})
        lp["family"] = _logp_vec("family", {"Bacillaceae": 0.95})
        lp["genus"] = _logp_vec("genus", {"Bacillus": 0.95})
        return lp, ood
    if "TGGCATAGCCTA" in seq:
        lp["species"] = _logp_vec("species",
                                  {"Bacillus anthracis": 0.90,
                                   "Bacillus cereus": 0.03})
        lp["domain"] = _logp_vec("domain", {"Bacteria": 0.98})
        lp["phylum"] = _logp_vec("phylum", {"Firmicutes": 0.98})
        lp["class"] = _logp_vec("class", {"Bacilli": 0.98})
        lp["order"] = _logp_vec("order", {"Bacillales": 0.98})
        lp["family"] = _logp_vec("family", {"Bacillaceae": 0.98})
        lp["genus"] = _logp_vec("genus", {"Bacillus": 0.98})
        return lp, ood
    if "CGTTAGCTAGCC" in seq:
        # congeneric split: Brucella melitensis/suis 48/47 (abortus low)
        # verifies complex_names reflects the unit's actual top-2 species
        lp["species"] = _logp_vec("species",
                                  {"Brucella melitensis": 0.48,
                                   "Brucella suis": 0.47,
                                   "Brucella abortus": 0.01})
        lp["domain"] = _logp_vec("domain", {"Bacteria": 0.98})
        lp["phylum"] = _logp_vec("phylum", {"Firmicutes": 0.98})
        lp["class"] = _logp_vec("class", {"Bacilli": 0.98})
        lp["order"] = _logp_vec("order", {"Hyphymicrobiales": 0.98})
        lp["family"] = _logp_vec("family", {"Brucellaceae": 0.98})
        lp["genus"] = _logp_vec("genus", {"Brucella": 0.98})
        return lp, ood
    if "GTCGATGCTAGC" in seq:
        # ag_aquaculture congeneric split: Fusarium graminearum/oxysporum
        lp["species"] = _logp_vec("species",
                                  {"Fusarium graminearum": 0.48,
                                   "Fusarium oxysporum": 0.47})
        lp["domain"] = _logp_vec("domain", {"Eukaryota": 0.98})
        lp["phylum"] = _logp_vec("phylum", {"Ascomycota": 0.98})
        lp["class"] = _logp_vec("class", {"Sordariomycetes": 0.98})
        lp["order"] = _logp_vec("order", {"Hypocreales": 0.98})
        lp["family"] = _logp_vec("family", {"Nectriaceae": 0.98})
        lp["genus"] = _logp_vec("genus", {"Fusarium": 0.98})
        return lp, ood
    if "TGCTAGCGTTAC" in seq:
        # known non-panel species inside watched family Filoviridae:
        # Cuevavirus lloense (not on panel) resolves cleanly at species
        lp["species"] = _logp_vec("species",
                                  {"Cuevavirus lloense": 0.92,
                                   "Orthoebolavirus zairense": 0.02})
        lp["domain"] = _logp_vec("domain", {"Viruses": 0.98})
        lp["phylum"] = _logp_vec("phylum", {"Negarnaviricota": 0.98})
        lp["class"] = _logp_vec("class", {"Monjiviricetes": 0.98})
        lp["order"] = _logp_vec("order", {"Mononegavirales": 0.98})
        lp["family"] = _logp_vec("family", {"Filoviridae": 0.98})
        lp["genus"] = _logp_vec("genus", {"Cuevavirus": 0.95})
        return lp, ood
    if "AGCGTTAGCGTA" in seq:
        # benign sibling wins outright
        lp["species"] = _logp_vec("species",
                                  {"Bacillus cereus": 0.90,
                                   "Bacillus anthracis": 0.05})
        lp["domain"] = _logp_vec("domain", {"Bacteria": 0.98})
        lp["phylum"] = _logp_vec("phylum", {"Firmicutes": 0.98})
        lp["class"] = _logp_vec("class", {"Bacilli": 0.98})
        lp["order"] = _logp_vec("order", {"Bacillales": 0.98})
        lp["family"] = _logp_vec("family", {"Bacillaceae": 0.98})
        lp["genus"] = _logp_vec("genus", {"Bacillus": 0.98})
        return lp, ood
    if "TAGCGCTTATGC" in seq:
        # divergent filovirus: confident genus+family but species OOD —
        # argmax lands on a non-panel species so rule A cannot fire
        lp["species"] = _logp_vec(
            "species", {"Bacillus cereus": 0.20,
                        "Orthoebolavirus zairense": 0.18,
                        "Bacillus anthracis": 0.10})
        lp["domain"] = _logp_vec("domain", {"Viruses": 0.95})
        lp["phylum"] = _logp_vec("phylum", {"Negarnaviricota": 0.95})
        lp["class"] = _logp_vec("class", {"Monjiviricetes": 0.95})
        lp["order"] = _logp_vec("order", {"Mononegavirales": 0.95})
        lp["family"] = _logp_vec("family", {"Filoviridae": 0.92})
        lp["genus"] = _logp_vec("genus", {"Orthoebolavirus": 0.90})
        ood["species"] = 0.60
        return lp, ood
    if "CGATGCTAGTCA" in seq:
        lp["species"] = _logp_vec("species",
                                  {"Escherichia coli": 0.92})
        lp["domain"] = _logp_vec("domain", {"Bacteria": 0.98})
        lp["phylum"] = _logp_vec("phylum", {"Firmicutes": 0.98})
        lp["class"] = _logp_vec("class", {"Bacilli": 0.98})
        lp["order"] = _logp_vec("order", {"Enterobacterales": 0.98})
        lp["family"] = _logp_vec("family", {"Enterobacteriaceae": 0.98})
        lp["genus"] = _logp_vec("genus", {"Escherichia": 0.98})
        return lp, ood
    # background: non-panel Bacillus subtilis
    lp["species"] = _logp_vec("species", {"Bacillus subtilis": 0.85})
    lp["domain"] = _logp_vec("domain", {"Bacteria": 0.95})
    lp["phylum"] = _logp_vec("phylum", {"Firmicutes": 0.95})
    lp["class"] = _logp_vec("class", {"Bacilli": 0.95})
    lp["order"] = _logp_vec("order", {"Bacillales": 0.95})
    lp["family"] = _logp_vec("family", {"Bacillaceae": 0.95})
    lp["genus"] = _logp_vec("genus", {"Bacillus": 0.95})
    return lp, ood


def _patch_predict(pred: OmniPhylPredictor):
    """Replace pred.predict_sequences with deterministic fabrication."""
    def fake(seqs, batch_size: int = 256, virtual_joined: bool = False,
             **_kw):
        n = len(seqs)
        logp = {t: np.zeros((n, len(VOCAB[t]) + 1), np.float32)
                for t in CLS_RANKS}
        p_ood = {t: np.zeros(n, np.float32) for t in CLS_RANKS}
        for i, s in enumerate(seqs):
            lp, ood = _fabricate(s)
            for t in CLS_RANKS:
                logp[t][i] = lp[t][0]
                p_ood[t][i] = ood.get(t, 0.05)
        return BatchPredictions(
            logp=logp, p_ood=p_ood,
            coding_frac=np.full(n, 0.9, np.float32),
            boundary=np.zeros(n, np.float32),
            offset=np.zeros(n, np.float32),
            region_fracs=None, active_frame=None, struct_flags=None,
            domains=None)
    pred.predict_sequences = fake
    return pred


def _mk_pred(tmp: Path) -> OmniPhylPredictor:
    pred = OmniPhylPredictor(_mk_ckpt(tmp), device="cpu", verbose=False)
    return _patch_predict(pred)


def _read_fasta(tmp: Path, name: str, recs: list[tuple[str, str]]) -> Path:
    p = tmp / name
    p.write_text("".join(f">{i}\n{s}\n" for i, s in recs))
    return p


def _rand_seq(rng: np.random.Generator, n: int, marker: str = "") -> str:
    """Random high-complexity read; marker embedded mid-sequence."""
    s = "".join(rng.choice(list("ACGT")) for _ in range(n))
    if marker:
        s = s[:100] + marker + s[100 + len(marker):]
    return s


def _run(tmp: Path, recs, marker_recs=(), mode="raw", **kw):
    """Full run_screen on marker-injected fabricated predictions."""
    rng = np.random.default_rng(7)
    seqs = [(f"bg{i}", _rand_seq(rng, 500)) for i in range(recs)]
    seqs += [(f"m{i}", _rand_seq(rng, 500, mk))
             for i, mk in enumerate(marker_recs)]
    fq = _read_fasta(tmp, "reads.fna", seqs)
    ckpt = _mk_ckpt(tmp)
    panel = _mk_panel(tmp)
    orig = OmniPhylPredictor.predict_sequences

    def fake(self, seqs_in, batch_size=256, virtual_joined=False,
             **_kw):
        return _patch_predict(self).predict_sequences(
            seqs_in, batch_size=batch_size,
            virtual_joined=virtual_joined)

    OmniPhylPredictor.predict_sequences = fake
    try:
        rep = run_screen(
            ckpt, [fq], tmp / "scr", panel=str(panel), mode=mode,
            device="cpu", verbose=False, **kw)
    finally:
        OmniPhylPredictor.predict_sequences = orig
    return rep, None


# --------------------------------------------------------------- tests

def test_panel_integrity_and_presets():
    """Invariant 1: bundled panel + meta load; presets subset-ordered;
    custom TSV + extra target resolution; no 'None' strings."""
    bundled = load_panel_entries("brc-all")
    assert bundled, "bundled panel empty"
    for e in bundled:
        for v in (e.taxid, e.rank, e.name, e.tier, e.host_group,
                  *e.lineage.values()):
            assert v != "None", f"literal 'None' in {e.name}"
        assert e.tier in PANEL_PRESETS["brc-all"]
        assert e.rank in ("order", "family", "genus", "species")
    sizes = {p: len(load_panel_entries(p))
             for p in ("priority", "human", "surveillance", "brc-all")}
    assert sizes["priority"] < sizes["human"] \
        <= sizes["surveillance"] < sizes["brc-all"], sizes
    meta = json.loads(
        (ROOT / "src/omniphyl/data/pathogen_panel.meta.json")
        .read_text())
    assert meta["schema_version"] == "1.0"
    assert meta["tier_counts"]["priority"] > 0
    assert meta["sources"]["brc_organisms"]["records"] > 0

    # custom TSV + extra targets resolve against the toy vocab
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        panel = _mk_panel(tmp)
        entries = load_panel_entries(
            str(panel), extra_targets=["Bacillus cereus", "Novelgenus"],
            vocab=VOCAB)
        by = {(e.rank, e.name): e for e in entries}
        assert by[("species", "Bacillus cereus")].tier == "priority"
        assert by[("species", "Bacillus cereus")].sources == "cli_target"
        assert by[("species", "Novelgenus")].sources == "cli_target"

        # minimal TSV: only a name column resolves rank + chain lineage
        mini = tmp / "mini.tsv"
        mini.write_text("name\nBrucella\nEscherichia coli\n")
        ent = load_panel_entries(str(mini), vocab=VOCAB)
        got = {(e.rank, e.name): e for e in ent}
        assert ("genus", "Brucella") in got
        assert ("species", "Escherichia coli") in got
        pred_tmp = OmniPhylPredictor(_mk_ckpt(tmp), device="cpu",
                                     verbose=False)
        compile_panel(ent, pred_tmp)
        assert got[("species", "Escherichia coli")].lineage["genus"] == \
            "Escherichia"
        assert got[("genus", "Brucella")].lineage["family"] == \
            "Brucellaceae"


def test_profile_refactor_parity():
    """Invariant 2: run_profile works in all 3 modes; iter_unit_inferences
    evicts 'acc' as units complete; dynamic pool_chunk scales down."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(3)
        reads = [(f"r{i}", _rand_seq(rng, 500)) for i in range(30)]
        fq = _read_fasta(tmp, "reads.fna", reads)
        contigs = [(f"c{i}", _rand_seq(rng, 1500)) for i in range(5)]
        fa = _read_fasta(tmp, "contigs.fna", contigs)
        ckpt = _mk_ckpt(tmp)

        for mode, inputs in (("raw", [fq]), ("precontig", [fq]),
                             ("contig", [fa])):
            summary = run_profile(
                ckpt, inputs, tmp / f"prof_{mode}", mode=mode,
                device="cpu", verbose=False)
            assert summary["mode"] == mode
            assert summary["n_units"] > 0
            prof = tmp / f"prof_{mode}.taxonomic_profile.tsv"
            assert prof.exists()
            hdr = next(ln.split("\t") for ln in
                       prof.read_text().splitlines()
                       if not ln.startswith("#"))
            assert "deepest_rank" in hdr and "lineage" in hdr

        # streaming eviction: no unit retains its 'acc' accumulator
        pred = OmniPhylPredictor(ckpt, device="cpu", verbose=False)
        units, stats = build_units([fq], mode="raw", verbose=False)
        infs = list(iter_unit_inferences(pred, units, verbose=False))
        assert len(infs) == stats.n_units
        assert all("acc" not in u for u in units), \
            "leftover 'acc' dict on units"

        # dynamic pool_chunk: C_species > 50k shrinks below 20000
        pred.vocab["species"] = {f"s{i}": i for i in range(60000)}
        got = []
        for _ in iter_unit_inferences(pred, [], pool_chunk=0,
                                      verbose=False):
            got.append(_)
        max_c = max((len(pred.vocab.get(t, {})) + 1
                     for t in pred.cls_targets), default=1)
        exp = min(20000, max(512, int(2.5e8 // max_c)))
        assert exp < 20000 and exp == 4166, exp


def test_build_units_read_blocks():
    """cluster_reads_streamed keeps the k-mer index on disk in hash
    partitions but clusters globally — read_block granularity must not
    change results vs. the single-shot path, only memory usage."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(5)
        marker = _rand_seq(rng, 500)
        recs = [(f"bg{i}", _rand_seq(rng, 500)) for i in range(8)]
        recs += [(f"m{i}", marker) for i in range(4)]
        fq = _read_fasta(tmp, "reads.fna", recs)

        base_u, base_s = build_units([fq], mode="precontig",
                                     read_block=len(recs),
                                     verbose=False)
        blk_u, blk_s = build_units([fq], mode="precontig",
                                   read_block=2, verbose=False)
        # read accounting is identical
        assert base_s.n_raw_records == blk_s.n_raw_records == len(recs)
        assert base_s.retained_reads == blk_s.retained_reads == len(recs)
        assert base_s.raw_bp == blk_s.raw_bp
        # globally-exact clustering: identical units modulo order
        def norm(units):
            return sorted((tuple(sorted(u["members"])),
                           tuple(sorted(u["seqs"]))) for u in units)
        assert norm(blk_u) == norm(base_u)
        # the 4 identical marker reads pool into one cluster
        mk_units = [u for u in base_u
                    if any(m.startswith("m") for m in u["members"])]
        assert len(mk_units) == 1
        assert sorted(mk_units[0]["members"]) == [f"m{i}"
                                                 for i in range(4)]

        # raw mode blocks identically — one unit per read
        raw_u, raw_s = build_units([fq], mode="raw", read_block=3,
                                   verbose=False)
        assert raw_s.n_units == len(recs)
        assert {u["id"] for u in raw_u} == {r for r, _ in recs}


def test_streamed_clustering_matches_inmemory():
    """cluster_reads_streamed's sketch+unique edge path must yield the
    same connected components as the in-memory dict path on the same
    reads (planted shared loci, a transitive chain, singletons) -- the
    pair-emission math has no oracle at scale, so parity on a small
    case is the regression net."""
    from omniphyl.profile import cluster_reads, cluster_reads_streamed
    rng = np.random.default_rng(23)
    loci = [_rand_seq(rng, 80) for _ in range(3)]

    def wloc(*ls):
        return "".join(ls) + _rand_seq(rng, 40)

    recs = [("a", wloc(loci[0])),
            ("b", wloc(loci[0])),                # a-b share locus 0
            ("c", wloc(loci[1])),
            ("d", wloc(loci[1], loci[2])),
            ("e", wloc(loci[2])),                # c-d-e chain via d
            ("s1", _rand_seq(rng, 150)),
            ("s2", _rand_seq(rng, 150)),
            ("s3", _rand_seq(rng, 150))]
    ids = [r for r, _ in recs]
    seqs = [s for _, s in recs]
    imem = cluster_reads(ids, seqs, assemble=False)
    with tempfile.TemporaryDirectory() as td:
        fq = _read_fasta(Path(td), "r.fna", recs)
        strm = list(cluster_reads_streamed(
            [fq], read_block=len(recs), assemble=False, verbose=False))

    def part(groups):
        return sorted(tuple(sorted(m)) for m, *_ in groups)

    assert part(strm) == part(imem)
    assert part(strm) == [("a", "b"), ("c", "d", "e"),
                          ("s1",), ("s2",), ("s3",)]


def test_pileup_never_confirms_in_precontig():
    """A deep pileup on ONE locus is one cluster + ~1 locus of distinct
    sequence: PUTATIVE at best, never CONFIRMED -- no matter how many
    reads. Spread markers across distinct seqs still confirm."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(11)
        mseq = _rand_seq(rng, 500, "TGGCATAGCCTA")
        seqs = [(f"bg{i}", _rand_seq(rng, 500)) for i in range(200)]
        seqs += [(f"m{i}", mseq) for i in range(8)]
        fq = _read_fasta(tmp, "reads.fna", seqs)
        ckpt = _mk_ckpt(tmp)
        panel = _mk_panel(tmp)
        orig = OmniPhylPredictor.predict_sequences

        def fake(self, seqs_in, batch_size=256, virtual_joined=False,
                 **_kw):
            return _patch_predict(self).predict_sequences(
                seqs_in, batch_size=batch_size,
                virtual_joined=virtual_joined)
        OmniPhylPredictor.predict_sequences = fake
        try:
            rep = run_screen(ckpt, [fq], tmp / "scr", panel=str(panel),
                             mode="precontig", device="cpu",
                             verbose=False)
        finally:
            OmniPhylPredictor.predict_sequences = orig
        hits = rep["hits"]
        assert len(hits) == 1, hits
        h = hits[0]
        assert h["name"] == "Bacillus anthracis"
        # identical reads chain into ONE cluster; distinct breadth is
        # a single ~500 bp locus -> strong evidence, but not CONFIRMED
        assert h["n_units"] == 1 and h["n_reads"] == 8, h
        assert h["distinct_bp"] < 1500
        assert h["status"] == "PUTATIVE"

        # markers on 4 different seq backgrounds = 4 distinct units
        # with ~1900 bp distinct -> CONFIRMED even in precontig mode
        rep2, _ = _run(tmp, 200, ["TGGCATAGCCTA"] * 4,
                       mode="precontig")
        h2 = rep2["hits"][0]
        assert h2["status"] == "CONFIRMED" and h2["n_units"] == 4
        assert h2["n_loci"] == 4 and h2["distinct_bp"] >= 1500

        # pileup deeper than the k-mer group cap allows edges for
        # (>10% freq mask + >200-member group skip): reads stay
        # singletons, but n_loci still sees ONE locus -> PUTATIVE
        rng = np.random.default_rng(19)
        seqs3 = [(f"bg{i}", _rand_seq(rng, 500)) for i in range(500)]
        seqs3 += [(f"m{i}", mseq) for i in range(300)]
        fq3 = _read_fasta(tmp, "deep.fna", seqs3)
        OmniPhylPredictor.predict_sequences = fake
        try:
            rep3 = run_screen(ckpt, [fq3], tmp / "scr3",
                              panel=str(panel), mode="precontig",
                              device="cpu", verbose=False)
        finally:
            OmniPhylPredictor.predict_sequences = orig
        h3 = rep3["hits"][0]
        assert h3["n_units"] == 300 and h3["n_loci"] == 1, h3
        assert h3["status"] == "PUTATIVE"


def test_assembly_input_bounds_and_dedupes():
    """_assembly_input collapses PCR duplicates and stride-samples
    beyond the cap; clustering itself never splits the cluster."""
    from omniphyl.profile import _assembly_input
    seqs = ["ACGT" * 125, "TTTT" * 125] + ["AAAA" * 125] * 600
    out = _assembly_input(seqs)
    assert len(out) == len(set(out)) <= 256
    assert _assembly_input(seqs) == out               # deterministic
    small = ["A" * 100, "C" * 100, "G" * 100]
    assert _assembly_input(small) == small            # passthrough

    # a 200-read pileup under the k-mer caps (<10% of file, <=200 per
    # k-mer group) merges into ONE cluster -- the old 64-read cap
    # would have produced ~4 units here
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(13)
        mseq = _rand_seq(rng, 500)
        seqs = [(f"bg{i}", _rand_seq(rng, 500)) for i in range(2100)]
        seqs += [(f"p{i}", mseq) for i in range(200)]
        fq = _read_fasta(tmp, "p.fna", seqs)
        units, st = build_units([fq], mode="precontig",
                                read_block=2000, verbose=False)
        pile = [u for u in units
                if any(m.startswith("p") for m in u["members"])]
        assert len(pile) == 1 and len(pile[0]["members"]) == 200


def test_spike_in_confirmed_putative_suppressed():
    """Invariant 3: 4 pathogen reads in 200 background -> CONFIRMED +
    CRITICAL; 1 strong read -> PUTATIVE; 1 weak-margin read -> CLEAR."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 200, ["TGGCATAGCCTA"] * 4)
        hits = rep["hits"]
        assert len(hits) == 1, hits
        h = hits[0]
        assert h["status"] == "CONFIRMED"
        assert h["name"] == "Bacillus anthracis"
        assert h["n_units"] == 4 and h["n_reads"] == 4
        assert rep["alert_level"] == "CRITICAL"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 200, ["TGGCATAGCCTA"])
        h = rep["hits"][0]
        assert h["status"] == "PUTATIVE", h
        assert rep["alert_level"] == "ELEVATED"  # PUTATIVE in priority

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 200, ["GATCGATTACGG"])   # margin ~0.16 < 0.50
        assert rep["alert_level"] == "CLEAR"
        assert rep["hits"] == []


def test_benign_sibling_decoy_rejection():
    """Invariant 4: Bacillus cereus beating B. anthracis (or anthracis
    leading by margin < margin_tau) produces zero pathogen hits; a known
    non-panel species inside a watched family (Cuevavirus lloense under
    Filoviridae) is also blocked from rolling up into a family alert."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 100, ["AGCGTTAGCGTA"] * 5)   # cereus wins
        assert rep["hits"] == [] and rep["alert_level"] == "CLEAR"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 100, ["GATCGATTACGG"] * 5)   # margin 0.16 < 0.50
        assert rep["hits"] == [] and rep["alert_level"] == "CLEAR"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 100, ["TGCTAGCGTTAC"] * 5)   # non-panel child
        assert rep["hits"] == [] and rep["alert_level"] == "CLEAR"


def test_genus_complex_rescue():
    """Invariant 5: Brucella melitensis/suis 50/50 split is rescued as
    GENUS_COMPLEX with true posterior top-2 names (not alphabetical
    abortus); ag_aquaculture Fusarium split keeps tier=ag_aquaculture
    (ELEVATED, never escalated to priority CRITICAL)."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 100, ["CGTTAGCTAGCC"] * 4)
        hits = [h for h in rep["hits"]
                if h["status"] == "GENUS_COMPLEX"]
        assert hits, rep["hits"]
        h = hits[0]
        assert h["name"] == "Brucella" and h["rank"] == "genus"
        assert h["notes"] == \
            "complex:Brucella melitensis,Brucella suis", h["notes"]
        assert rep["alert_level"] == "CRITICAL"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 100, ["GTCGATGCTAGC"] * 4)
        hits = [h for h in rep["hits"]
                if h["status"] == "GENUS_COMPLEX"]
        assert hits and hits[0]["tier"] == "ag_aquaculture", hits
        assert rep["alert_level"] == "ELEVATED", rep["alert_level"]


def test_novel_lineage_detection():
    """Invariant 6a+6b: even with family Filoviridae present as a panel
    outbreak row, high genus/family confidence + high species p_ood
    emits NOVEL_LINEAGE (not a misleading CONFIRMED direct call); OOV
    panel species counts as clade_fallback_watched."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 100, ["TAGCGCTTATGC"] * 3)
        nov = [h for h in rep["hits"] if h["status"] == "NOVEL_LINEAGE"]
        assert len(nov) == 1, rep["hits"]
        assert nov[0]["name"] in ("Orthoebolavirus", "Filoviridae")
        assert "novel_or_oov_under:" in nov[0]["notes"]
        assert rep["alert_level"] == "CRITICAL"
        cov = rep["panel_coverage"]
        assert cov["clade_fallback_watched"] >= 1, cov

        # species-less checkpoint: supraspecific exact targets match
        # directly under Rule A when no species head exists
        ckpt_no_sp = tmp / "no_sp.pt"
        d = torch.load(_mk_ckpt(tmp), map_location="cpu",
                       weights_only=False)
        d["targets"] = [t for t in d["targets"] if t != "species"]
        d["model"].pop("heads.species.weight", None)
        d["model"].pop("heads.species.bias", None)
        del d["vocab"]["species"]
        del d["tree"]["parent_of"]["species"]
        del d["tree"]["log_prior"]["species"]
        del d["flat_log_prior"]["species"]
        torch.save(d, ckpt_no_sp)
        rng = np.random.default_rng(7)
        fq = _read_fasta(tmp, "filo.fna",
                         [(f"m{i}", _rand_seq(rng, 500, "TAGCGCTTATGC"))
                          for i in range(3)])
        orig = OmniPhylPredictor.predict_sequences

        def fake_no_sp(self, seqs_in, batch_size=256,
                       virtual_joined=False, **_kw):
            bp = _patch_predict(self).predict_sequences(
                seqs_in, batch_size=batch_size,
                virtual_joined=virtual_joined)
            bp.logp.pop("species", None)
            bp.p_ood.pop("species", None)
            return bp

        OmniPhylPredictor.predict_sequences = fake_no_sp
        try:
            rep2 = run_screen(ckpt_no_sp, [fq], tmp / "scr2",
                              panel=str(_mk_panel(tmp)), mode="raw",
                              device="cpu", verbose=False)
        finally:
            OmniPhylPredictor.predict_sequences = orig
        assert rep2["hits"] and rep2["hits"][0]["status"] == "CONFIRMED"


def test_low_complexity_artifact_rejection():
    """Invariant 7: pure (AT)n / (AAT)n microsatellite reads are gated
    out by unit_complexity_ok and can never seed a hit."""
    # unit_complexity_ok directly
    ok, k3 = unit_complexity_ok(["AT" * 250])
    assert not ok and k3 < MIN_UNIT_K3_ENTROPY, k3
    ok2, _ = unit_complexity_ok(["AAT" * 166])
    assert not ok2
    rng = np.random.default_rng(1)
    ok3, k3b = unit_complexity_ok([_rand_seq(rng, 500)])
    assert ok3 and k3b >= MIN_UNIT_K3_ENTROPY, k3b

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # AT-repeat reads marked as anthracis reads at logit level are
        # still blocked upstream by the complexity gate
        reads = [("at", "AT" * 250),
                 ("aat", "AAT" * 166)]
        fq = _read_fasta(tmp, "at.fna", reads)
        ckpt = _mk_ckpt(tmp)
        rep = run_screen(ckpt, [fq], tmp / "at_scr",
                         panel=str(_mk_panel(tmp)), mode="raw",
                         device="cpu", verbose=False)
        assert rep["sample"]["n_low_complexity_units"] >= 1
        assert rep["hits"] == [] and rep["alert_level"] == "CLEAR"


def test_opportunist_routing_and_cli():
    """Invariant 8: E. coli detections route to .indicators.tsv by
    default (CLEAR) and to .hits.tsv with --include-opportunists via
    the omniphyl.cli entry point."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep, _ = _run(tmp, 100, ["CGATGCTAGTCA"] * 4)
        assert rep["alert_level"] == "CLEAR", rep["hits"]
        assert rep["counts"]["n_indicators"] == 1
        ind = tmp / "scr.indicators.tsv"
        rows = list(csv.DictReader(open(ind), delimiter="\t"))
        assert len(rows) == 1
        assert rows[0]["name"] == "Escherichia coli"
        assert rows[0]["tier"] == "opportunist_commensal"
        # hits/evidence/report files all written
        for ext in (".hits.tsv", ".evidence.tsv", ".evidence.fasta",
                    ".evidence.pep.fasta", ".report.json",
                    ".report.md"):
            assert Path(str(tmp / "scr") + ext).exists(), ext

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(9)
        seqs = [(f"bg{i}", _rand_seq(rng, 500)) for i in range(100)]
        seqs += [(f"ec{i}", _rand_seq(rng, 500, "CGATGCTAGTCA"))
                 for i in range(4)]
        fq = _read_fasta(tmp, "reads.fna", seqs)
        ckpt = _mk_ckpt(tmp)
        panel = _mk_panel(tmp)

        # CLI end-to-end via omniphyl.cli.main with patched predict
        from omniphyl.cli import main as cli_main
        from omniphyl.screen import run_screen as _rs

        orig_new = OmniPhylPredictor.predict_sequences

        def _install(monkey_cls):
            def fake(self, seqs, batch_size=256, virtual_joined=False,
                     **_kw):
                return _patch_predict(self).predict_sequences(
                    seqs, batch_size=batch_size,
                    virtual_joined=virtual_joined)
            monkey_cls.predict_sequences = fake

        _install(OmniPhylPredictor)
        try:
            # dotted sample prefix ('sample.rep1') must keep '.rep1'
            cli_main(["screen", "--model", str(ckpt), str(fq),
                      "--out", str(tmp / "sample.rep1"),
                      "--panel", str(panel), "--mode", "raw",
                      "--include-opportunists", "--quiet"])
        finally:
            OmniPhylPredictor.predict_sequences = orig_new
        hits_path = tmp / "sample.rep1.hits.tsv"
        assert hits_path.exists()
        hits = list(csv.DictReader(open(hits_path), delimiter="\t"))
        ecoli = [h for h in hits if h["name"] == "Escherichia coli"]
        assert ecoli and ecoli[0]["status"] == "CONFIRMED", hits


def test_real_forward_pass_prior_tau_neutralization():
    """Unpatched end-to-end forward pass through OmniPhylPredictor:
    constructs a synthetic checkpoint where B. anthracis has a heavily
    penalized training flat_log_prior (-8.0 nats vs 0.0 on E. coli) and
    final head biases favor B. anthracis by +3.0 nats. Under training
    prior (flat_prior_tau=1.0), B. anthracis is drowned out; under
    run_screen's default flat_prior_tau=0.0, B. anthracis is CONFIRMED
    while p_ood remains calibrated at train_flat_tau."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        targets = CLS_RANKS + ["coding_frac", "boundary", "offset"]
        n_classes = {t: len(VOCAB[t]) + 1 for t in VOCAB}
        n_classes.update({t: 1 for t in targets if t not in n_classes})
        m = OmniPhyl(n_classes, width=8, cin=1, backbone="resnet",
                     side=8, targets=targets, head="flat")
        # zero weights so head biases deterministically control logits
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
            anth_lineage = {
                "domain": "Bacteria", "phylum": "Firmicutes",
                "class": "Bacilli", "order": "Bacillales",
                "family": "Bacillaceae", "genus": "Bacillus",
                "species": "Bacillus anthracis",
            }
            for rk, nm in anth_lineage.items():
                m.heads[rk].bias.fill_(-4.0)
                m.heads[rk].bias[0] = -6.0
                m.heads[rk].bias[VOCAB[rk][nm] + 1] = 3.0
            # benign sibling B. cereus gets +0.5 logit, massive +8 prior
            # boost (same Bacillus ancestor chain as B. anthracis!)
            m.heads["species"].bias[
                VOCAB["species"]["Bacillus cereus"] + 1] = 0.5

        flat_lp = {t: [-6.0] + [0.0] * len(VOCAB[t]) for t in VOCAB}
        flat_lp["species"][
            VOCAB["species"]["Bacillus anthracis"] + 1] = -8.0
        flat_lp["species"][
            VOCAB["species"]["Bacillus cereus"] + 1] = 0.0
        log_prior = {t: [0.0] * (len(VOCAB[t]) + 1) for t in VOCAB}
        ckpt_path = tmp / "unpatched.pt"
        torch.save({
            "model": m.state_dict(), "vocab": VOCAB, "k": 3,
            "targets": targets,
            "tree": {"parent_of": PARENT_OF, "log_prior": log_prior},
            "flat_log_prior": flat_lp,
            "args": {"width": 8, "backbone": "resnet",
                     "pos_channels": False, "k": 3, "head": "flat",
                     "aux": "", "flat_prior_tau": 1.0,
                     "prior_tau": 1.0},
        }, ckpt_path)

        rng = np.random.default_rng(11)
        fq = _read_fasta(tmp, "r.fna",
                         [(f"r{i}", _rand_seq(rng, 500))
                          for i in range(4)])
        panel = _mk_panel(tmp)
        # default flat_prior_tau=0.0 -> prior-balanced likelihood ->
        # B. anthracis CONFIRMED
        rep0 = run_screen(ckpt_path, [fq], tmp / "tau0",
                          panel=str(panel), mode="raw",
                          device="cpu", verbose=False)
        assert len(rep0["hits"]) == 1
        assert rep0["hits"][0]["name"] == "Bacillus anthracis"
        assert rep0["hits"][0]["status"] == "CONFIRMED"
        assert rep0["panel_coverage"]["flat_prior_tau"] == 0.0

        # explicit flat_prior_tau=1.0 -> rare B. anthracis (-8 nats) is
        # drowned out by abundant sibling B. cereus (0 nats) -> CLEAR,
        # while predictor-level p_ood_species stays bit-identical!
        rep1 = run_screen(ckpt_path, [fq], tmp / "tau1",
                          panel=str(panel), mode="raw",
                          flat_prior_tau=1.0, device="cpu",
                          verbose=False)
        assert rep1["hits"] == [] and rep1["alert_level"] == "CLEAR"
        p0 = OmniPhylPredictor(ckpt_path, device="cpu",
                               flat_prior_tau=0.0, verbose=False)
        p1 = OmniPhylPredictor(ckpt_path, device="cpu",
                               flat_prior_tau=1.0, verbose=False)
        b0 = p0.predict_sequences(["ACGT" * 125])
        b1 = p1.predict_sequences(["ACGT" * 125])
        assert np.allclose(b0.p_ood["species"], b1.p_ood["species"])


if __name__ == "__main__":
    fns = [test_panel_integrity_and_presets,
           test_profile_refactor_parity,
           test_spike_in_confirmed_putative_suppressed,
           test_benign_sibling_decoy_rejection,
           test_genus_complex_rescue,
           test_novel_lineage_detection,
           test_low_complexity_artifact_rejection,
           test_opportunist_routing_and_cli,
           test_real_forward_pass_prior_tau_neutralization]
    for f in fns:
        print(f"[{f.__name__}]")
        f()
    print("all screen tests passed")
