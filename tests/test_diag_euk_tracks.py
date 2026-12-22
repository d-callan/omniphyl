"""Unit tests for scripts/diag_euk_tracks.py pure helpers."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import diag_euk_tracks as det  # noqa: E402


# ------------------------------------------------------------ pr_curve

def test_pr_auc_perfect():
    scores = np.array([0.9, 0.8, 0.1, 0.05])
    truth = np.array([True, True, False, False])
    assert abs(det.pr_auc(scores, truth) - 1.0) < 1e-9


def test_pr_auc_randomish_bounded():
    rng = np.random.default_rng(0)
    scores = rng.random(500)
    truth = rng.random(500) < 0.3
    a = det.pr_auc(scores, truth)
    assert 0.0 <= a <= 1.0


def test_pr_curve_ties_aggregated():
    # tied scores must be grouped: precision at a tie is computed over
    # the whole tie block, not per element within it
    scores = np.array([1.0, 1.0, 0.5])
    truth = np.array([True, False, True])
    rec, prec = det.pr_curve(scores, truth)
    # first (and only non-trivial) point: both score-1 items together
    assert rec[0] == 0.5  # 1 of 2 positives
    assert prec[0] == 0.5  # 1 tp / 2 predicted


def test_threshold_sweep_keys_and_math():
    scores = np.array([0.9, 0.4, 0.2, 0.05])
    truth = np.array([True, True, False, False])
    out = det.threshold_sweep(scores, truth, (0.5, 0.1))
    assert set(out) == {"0.5", "0.1"}
    # t=0.5: only first predicted -> tp=1, sn=0.5, sp=1.0
    assert out["0.5"]["sn"] == 0.5 and out["0.5"]["sp"] == 1.0
    # t=0.1: first three predicted -> tp=2 fp=1
    assert out["0.1"]["sn"] == 1.0
    assert abs(out["0.1"]["sp"] - 2 / 3) < 1e-3


# ----------------------------------------------------------- state_truth

def test_state_truth_intron_gap():
    rows = [("t1", "+", (100, 200)), ("t1", "+", (300, 400))]
    st = det.state_truth(rows, 1000)
    assert st["cds_p"][150] and st["cds_p"][350]
    assert not st["cds_p"][250]
    assert st["int_p"][250] and not st["int_m"][250]
    # donor/acceptor boundaries: intron is [200, 300)
    assert st["int_p"][200] and st["int_p"][299]
    assert not st["int_p"][199] and not st["int_p"][300]


def test_state_truth_minus_strand():
    rows = [("t1", "-", (100, 200)), ("t1", "-", (300, 400))]
    st = det.state_truth(rows, 1000)
    assert st["cds_m"][150] and not st["cds_p"][150]
    assert st["int_m"][250] and not st["int_p"][250]


def test_state_truth_cds_wins_over_intron():
    # transcript A intron spans transcript B's CDS on other strand:
    # CDS wins per the documented priority
    rows = [("tA", "+", (100, 150)), ("tA", "+", (500, 600)),
            ("tB", "-", (200, 300))]
    st = det.state_truth(rows, 1000)
    assert st["cds_m"][250]
    assert not st["int_p"][250]


def test_state_truth_single_exon_no_intron():
    rows = [("t1", "+", (100, 200))]
    st = det.state_truth(rows, 1000)
    assert not st["int_p"].any()


# -------------------------------------------------------- low complexity

def test_low_complexity_homopolymer():
    seq = "A" * 500
    mask = det.low_complexity_mask(seq)
    assert mask[:480].all()


def test_low_complexity_random_passes():
    rng = np.random.default_rng(1)
    seq = "".join(rng.choice(list("ACGT"), 2000))
    mask = det.low_complexity_mask(seq)
    assert mask.mean() < 0.1


def test_low_complexity_ambiguous_skipped():
    # N-filled windows are never flagged low-complexity
    seq = "N" * 500
    assert not det.low_complexity_mask(seq).any()


def test_low_complexity_dinucleotide_repeat():
    seq = "AT" * 300
    assert det.low_complexity_mask(seq).mean() > 0.8


def test_kmer_entropy_bounds():
    assert det.kmer_entropy("AAAAAAAAAAAA") < 0.05
    rng = np.random.default_rng(2)
    seq = "".join(rng.choice(list("ACGT"), 3000))
    assert det.kmer_entropy(seq) > 0.9


# -------------------------------------------------------- fp_attribution

def test_fp_attribution_categories():
    L = 2000
    rows = [("t1", "+", (100, 200)), ("t1", "+", (300, 400))]
    truth = det.state_truth(rows, L)
    fp = np.zeros(L, dtype=bool)
    fp[250] = True    # inside the intron [200, 300)
    fp[1500] = True   # clean intergenic
    lowc = np.zeros(L, dtype=bool)
    out = det.fp_attribution(fp, truth, {}, lowc)
    assert out["n_fp"] == 2
    assert out["frac_in_intron"] == 0.5
    assert out["frac_clean_intergenic"] == 0.5


def test_fp_attribution_near_feature_not_clean():
    L = 2000
    rows = [("t1", "+", (100, 200))]
    truth = det.state_truth(rows, L)
    fp = np.zeros(L, dtype=bool)
    fp[250] = True  # within dist_bp of CDS even though not in a feature
    lowc = np.zeros(L, dtype=bool)
    out = det.fp_attribution(fp, truth, {}, lowc, dist_bp=200)
    assert out["frac_clean_intergenic"] == 0.0


def test_fp_attribution_empty():
    fp = np.zeros(100, dtype=bool)
    out = det.fp_attribution(fp, {"int_p": fp, "int_m": fp,
                                  "cds_p": fp, "cds_m": fp}, {}, fp)
    assert out == {"n_fp": 0}


# -------------------------------------------------------- dissect_intron

def _gene(start, end, exons=None, introns=None):
    return {"start": start, "end": end,
            "exons": exons or [(start, end)],
            "introns": introns or []}


def test_dissect_retained_as_cds():
    # predicted gene covers the whole intron span as CDS
    genes = [_gene(100, 900, exons=[(100, 900)])]
    assert det.dissect_intron(300, 500, genes) == "retained_as_cds"


def test_dissect_whole_gene_missed():
    genes = [_gene(5000, 6000)]
    assert det.dissect_intron(300, 500, genes) == "whole_gene_missed"


def test_dissect_alt_splice_shared_donor():
    genes = [_gene(100, 900, exons=[(100, 300), (700, 900)],
                  introns=[(300, 700)])]
    # true intron [300, 500): predicted shares donor 300, not acceptor
    assert det.dissect_intron(300, 500, genes) == "alt_splice_shared_don"


def test_dissect_gene_split():
    # two predicted genes end/start inside the true intron span,
    # neither crosses both boundaries
    genes = [_gene(100, 350), _gene(450, 900)]
    assert det.dissect_intron(300, 500, genes) == "gene_split_here"


# ------------------------------------------------------------- quantiles

def test_quantiles_empty():
    assert det.quantiles([]) == {}


def test_quantiles_values():
    q = det.quantiles(range(100))
    assert q["q50"] == 49.5 and q["q99"] == 98.01


# ------------------------------------------------------- binned sections

def test_len_bin_edges():
    assert det._len_bin(0) == "0_60"
    assert det._len_bin(59) == "0_60"
    assert det._len_bin(60) == "60_150"
    assert det._len_bin(10000) == "400_inf"


def test_ilen_bin_edges():
    assert det._ilen_bin(50) == "0_200"
    assert det._ilen_bin(200) == "200_1000"
    assert det._ilen_bin(40000) == "32000_inf"


# ------------------------------------------------- refiner_tracks probes

def _mk_res(L=2400, B=150):
    """Minimal synthetic ContigResult like test_inference's."""
    from omniphyl.annotate import ContigResult
    nb = (L + B - 1) // B
    return ContigResult(
        contig="c", length=L, n_bins=nb, bin_width=B,
        p_region=np.zeros((nb, 4)), p_frame=np.zeros((nb, 8)),
        b_tracks=np.zeros((nb, 4)), p_boundary=np.zeros(nb),
        p_coding=np.zeros(nb), dtilde=np.zeros(nb), e_lex=np.zeros(nb))


def test_refiner_tracks_return_logits_shape():
    import torch  # noqa: F401  (skip hard if torch missing)
    from omniphyl.refiner import OmniPhylRefiner, refiner_tracks
    ref = OmniPhylRefiner()
    res = _mk_res()
    seq = "ACGT" * 600
    out = det.refiner_tracks(ref, seq, res, return_logits=True)
    assert len(out) == 4
    p_state, p_site, p_phase, logits = out
    L = len(seq)
    assert p_state.shape == (L, 7)
    assert logits.shape == p_site.shape
    # default call keeps 3-tuple
    out3 = det.refiner_tracks(ref, seq, res)
    assert len(out3) == 3


def test_refiner_tracks_zero_s1_changes_output():
    from omniphyl.refiner import OmniPhylRefiner, refiner_tracks
    ref = OmniPhylRefiner()
    res = _mk_res()
    # make stage-1 tracks nonzero so zeroing has an effect
    res.p_region[:, 0] = 0.8
    res.p_frame[:, 0] = 0.9
    seq = "ACGT" * 600
    torch_seed = 0
    import torch
    torch.manual_seed(torch_seed)
    full = refiner_tracks(ref, seq, res)[0]
    torch.manual_seed(torch_seed)
    zeroed = refiner_tracks(ref, seq, res, zero_s1=True)[0]
    # with random init + nonzero tracks the outputs should differ
    assert not np.allclose(full, zeroed)


def test_refiner_tracks_zero_s1_zeroes_stage1_columns_only():
    """zero_s1 must zero track columns 0..14 (channels 5..19) while
    preserving evidence columns 15/16 (dtilde, e_lex). Verified by
    capturing the tracks array passed to build_refiner_inputs."""
    import omniphyl.refiner as rf
    ref = rf.OmniPhylRefiner()
    res = _mk_res()
    res.p_region[:, 0] = 0.8
    res.dtilde[:] = 2.0
    res.e_lex[:] = 1.0
    seq = "ACGT" * 600

    captured = []
    orig = rf.build_refiner_inputs

    def spy(seq, res, lo, hi, w_ev, tracks=None, **kw):
        captured.append(tracks.copy())
        return orig(seq, res, lo, hi, w_ev, tracks=tracks, **kw)

    rf.build_refiner_inputs = spy
    try:
        rf.refiner_tracks(ref, seq, res, zero_s1=True)
    finally:
        rf.build_refiner_inputs = orig
    assert captured
    tr = captured[0]
    assert np.all(tr[:, :15] == 0.0)
    # evidence columns preserved (tanh-transformed, nonzero here)
    assert np.any(tr[:, 15] != 0.0) or np.any(tr[:, 16] != 0.0)

    captured.clear()
    rf.build_refiner_inputs = spy
    try:
        rf.refiner_tracks(ref, seq, res)
    finally:
        rf.build_refiner_inputs = orig
    assert np.any(captured[0][:, :15] != 0.0)


def test_refiner_tracks_deterministic():
    from omniphyl.refiner import OmniPhylRefiner, refiner_tracks
    ref = OmniPhylRefiner()
    ref.eval()
    res = _mk_res()
    seq = "ACGT" * 600
    a = refiner_tracks(ref, seq, res)[0]
    b = refiner_tracks(ref, seq, res)[0]
    assert np.allclose(a, b)
