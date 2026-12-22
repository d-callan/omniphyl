"""Unit tests for scripts/audit_prok_starts.py pure helpers."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import audit_prok_starts as aus  # noqa: E402
from omniphyl.io import revcomp  # noqa: E402


def _plus_construct():
    """Synthetic contig: AGGAGG ending at spacer 7 upstream of ATG at 30.

    start s=30 -> motif occupies genomic 17..22 (inclusive), positions
    -13..-8; intervening bases -7..-1 => spacer 7.
    """
    seq = list("T" * 200)
    motif = "AGGAGG"
    seq[17:23] = list(motif)
    seq[30:33] = list("ATG")
    return "".join(seq)


def test_upstream_window_plus_sd():
    seq = _plus_construct()
    w = aus.upstream_window(seq, 30, "+")
    assert w is not None and len(w) == 17
    sc = aus.score_sd(w)
    assert sc["best_len"] == 6
    assert sc["spacer"] == 7
    assert sc["has_canon_sd"] is True


def test_upstream_window_minus_matches_plus_revcomp():
    seq = _plus_construct()
    L = len(seq)
    rc = revcomp(seq)
    # plus-strand CDS [30, 33) maps to minus-strand CDS [L-33, L-30)
    w_plus = aus.upstream_window(seq, 30, "+")
    w_minus = aus.upstream_window(rc, L - 30, "-")
    assert w_minus == w_plus
    sc = aus.score_sd(w_minus)
    assert sc["best_len"] == 6 and sc["spacer"] == 7


def test_sd_negative_control():
    assert aus.score_sd("T" * 17)["has_canon_sd"] is False
    assert aus.score_sd("T" * 17)["best_len"] == 0
    out = aus.score_sd("C" * 17)
    assert out["best_len"] == 0 and out["max_matches"] <= 2


def test_sd_spacer_outside_canonical():
    # motif ending 3 nt before start (spacer 3) -> not canonical
    seq = list("T" * 100)
    seq[29:35] = list("AGGAGG")   # last base at -4; intervening = 3 nt
    seq[38:41] = list("ATG")
    w = aus.upstream_window("".join(seq), 38, "+")
    sc = aus.score_sd(w)
    assert sc["best_len"] == 6
    assert sc["spacer"] == 3
    assert sc["has_canon_sd"] is False


def test_pair_same_stop_signed_offsets():
    # plus: ref start 100, pred start 91 -> pred upstream-extended, d=-9
    ref = [("+", 100, 400)]
    pred = [("+", 91, 400)]
    exact, shifted, amb = aus.pair_same_stop(ref, pred)
    assert not exact and amb == 0 and len(shifted) == 1
    assert shifted[0]["d"] == -9
    # minus: ref CDS [100, 400); start coord = e = 400. pred [109, 409):
    # start coord 409 > 400 => upstream extension (larger genomic coord),
    # transcript-oriented d must also be negative (-9)
    # minus strand stop = low coord s; both must share s to pair
    ref = [("-", 100, 400)]
    pred = [("-", 100, 409)]
    exact, shifted, amb = aus.pair_same_stop(ref, pred)
    assert len(shifted) == 1 and shifted[0]["d"] == -9
    # exact match on both strands
    exact, shifted, _ = aus.pair_same_stop([("-", 100, 400)],
                                           [("-", 100, 400)])
    assert len(exact) == 1 and not shifted
    # ambiguous: two refs share a stop -> excluded
    exact, shifted, amb = aus.pair_same_stop(
        [("+", 100, 400), ("+", 130, 400)], [("+", 100, 400)])
    assert amb == 1 and not exact and not shifted


def test_parse_cds_metadata(tmp_path):
    gff = tmp_path / "t.gff"
    gff.write_text(
        "ctg\tRefSeq\tCDS\t10\t90\t.\t+\t0\t"
        "Parent=rna1;gene=dnaA;product=chromosomal replication initiator;"
        "inference=similar to AA sequence:SwissProt:P05648\n"
        "ctg\tRefSeq\tCDS\t200\t400\t.\t-\t0\t"
        "Parent=rna2;product=hypothetical protein;"
        "inference=ab initio prediction:GeneMarkS-2+\n")
    meta = aus.parse_cds_metadata(str(gff), "ctg")
    m1 = meta[("+", 9, 90)]
    assert m1["evidence_tier"] == "homology"
    assert m1["is_hypothetical"] is False
    m2 = meta[("-", 199, 400)]
    assert m2["evidence_tier"] == "ab_initio"
    assert m2["is_hypothetical"] is True


def test_step_cds_both_strands():
    """Probe-D step: sharp transition at rst vs flat at pst, both strands."""
    L = 300
    p_state = np.zeros((L, 7))
    p_site = np.zeros((L, 8))
    # plus: rst=150, pst=120; make p_cds step exactly at 150
    from omniphyl.refiner import ST_CDS_P, ST_CDS_M, ST_DUAL
    p_state[150:, ST_CDS_P] = 0.9
    p_state[:, ST_DUAL] = 0.0
    seq = list("A" * L)
    # in-frame ATGs at 120/150 (no stops in 'AAA' sequence)
    for x in (120, 150):
        seq[x:x + 3] = list("ATG")
    # stop codon upstream of 120 in-frame to bound the ORF scan: not
    # needed (AAA never stops); candidates limited by +-150 window
    shifted = [{"strand": "+", "stop": 250, "ref": [150, 250],
                "pred": [120, 250], "rstart": 150, "pstart": 120,
                "d": -30}]
    out = aus.audit_track_landscape("".join(seq), p_state, p_site,
                                    shifted, {"ATG"}, {"TAA", "TAG", "TGA"})
    assert out["cds_contrast"]["n"] == 1
    assert out["cds_contrast"]["ref_sharper"] == 1
    # minus strand: rst=150 means CDS hi end; step downstream = lower
    # genomic coords. CDS occupies genomic [x-30, x] below rst.
    p_state2 = np.zeros((L, 7))
    p_state2[:150, ST_CDS_M] = 0.9
    seq2 = list("A" * L)
    for x in (120, 150):  # minus-strand starts at hi-end coords
        seq2[x - 3:x] = list(revcomp("ATG"))
    shifted2 = [{"strand": "-", "stop": 60, "ref": [60, 150],
                 "pred": [60, 120], "rstart": 150, "pstart": 120,
                 "d": -30}]
    out2 = aus.audit_track_landscape("".join(seq2), p_state2, p_site,
                                     shifted2, {"ATG"},
                                     {"TAA", "TAG", "TGA"})
    assert out2["cds_contrast"]["n"] == 1
    assert out2["cds_contrast"]["ref_sharper"] == 1


def test_pyrodigal_coords():
    try:
        import pyrodigal  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("pyrodigal not installed")
    # use the audit_prodigal path end-to-end on a synthetic ORF contig
    seq = ("ATG" + "AAA" * 100 + "TAA") + "N" * 200 + \
          revcomp("ATG" + "CCC" * 80 + "TGA")
    res = aus.audit_prodigal(seq, 11, [], [], mode="pyrodigal")
    assert res is not None
    assert res["n_genes"] >= 1


# ------------------------------------------------- probe E: score margins

def _toy_tracks(L, cds_lo, cds_hi, strand="+", start_pos=None,
                p_start_val=0.5):
    """Synthetic state/site tracks: strongly coding in [lo, hi)."""
    p_state = np.zeros((L, 7), dtype=np.float32)
    p_state[:, 0] = 0.9  # intergenic default
    ch = 1 if strand == "+" else 3
    p_state[cds_lo:cds_hi, 0] = 0.05
    p_state[cds_lo:cds_hi, ch] = 0.9
    p_site = np.full((L, 8), 1e-4, dtype=np.float32)
    if start_pos is not None:
        sch = 0 if strand == "+" else 4
        p_site[start_pos, sch] = p_start_val
    p_phase = np.full((L, 6), 1.0 / 3.0, dtype=np.float32)
    return p_state, p_site, p_phase


def test_margin_pair_plus_strand_decomposition():
    """Longer ref start upstream of pred: exon term should favor ref."""
    L = 300
    seq = list("T" * L)
    # ref start at 60, pred start at 90 (both in-frame, same stop)
    for pos in (60, 90):
        seq[pos:pos + 3] = list("ATG")
    seq = "".join(seq)
    # strongly coding 45..150
    p_state, p_site, p_phase = _toy_tracks(L, 45, 150)
    # start-site probs: ref higher
    p_site[60, 0] = 0.8
    p_site[90, 0] = 0.5
    s_seq, p_start, P_ex, P_cds = aus._strand_arrays(
        seq, p_state, p_site, p_phase, "+", 0.5, 0.05)
    m = aus.score_margin_pair("+", 60, 90, None, L, s_seq, p_start,
                              P_ex, P_cds, ("ATG",), 60, 15.0, 1e-3,
                              0.0)
    assert m is not None
    # ref (60) extends further upstream into coding region; ref-minus-pred
    # exon integral P_ex[90] - P_ex[60] covers [60,90) which is coding
    assert m["delta_ex"] > 0
    # ref site prob higher -> positive site margin for ref
    assert m["delta_site"] > 0


def test_margin_pair_inframe_required():
    L = 200
    seq = list("T" * L)
    seq[60:63] = list("ATG")
    seq[91:94] = list("ATG")  # out of frame vs 60 (31 nt apart)
    seq = "".join(seq)
    p_state, p_site, p_phase = _toy_tracks(L, 45, 150)
    s_seq, p_start, P_ex, P_cds = aus._strand_arrays(
        seq, p_state, p_site, p_phase, "+", 0.5, 0.05)
    m = aus.score_margin_pair("+", 60, 91, None, L, s_seq, p_start,
                              P_ex, P_cds, ("ATG",), 60, 15.0, 1e-3, 0.0)
    assert m is None


def test_margin_pair_minus_strand_matches_plus():
    """Minus-strand pair processed in revcomp orientation, mirroring plus."""
    L = 300
    # plus reference: ATG at 60 (ref) and 90 (pred), coding 45..150
    seq = list("T" * L)
    for pos in (60, 90):
        seq[pos:pos + 3] = list("ATG")
    seq = "".join(seq)
    p_state, p_site, p_phase = _toy_tracks(L, 45, 150, "+")
    p_site[60, 0] = 0.8
    p_site[90, 0] = 0.5
    s_seq, p_start, P_ex, P_cds = aus._strand_arrays(
        seq, p_state, p_site, p_phase, "+", 0.5, 0.05)
    mp = aus.score_margin_pair("+", 60, 90, None, L, s_seq, p_start,
                               P_ex, P_cds, ("ATG",), 60, 15.0, 1e-3, 0.0)

    # minus mirror: _strand_arrays revcomps the genomic input internally,
    # so build the desired strand-oriented sequence with ATG at positions
    # 60 (ref) and 90 (pred), then reverse-complement it to obtain the
    # genomic input. strand-oriented rs = L - rst => rst = L - rs.
    target = list("T" * L)
    for pos in (60, 90):
        target[pos:pos + 3] = list("ATG")
    genomic = revcomp("".join(target))
    # coding in strand-oriented 45..150 = genomic [L-150, L-45)
    p_state_m, p_site_m, p_phase_m = _toy_tracks(L, L - 150, L - 45, "-")
    # minus site channel is indexed in genomic orientation; the reversed
    # array maps strand-oriented rs -> genomic index L - 1 - rs = rst - 1
    rst, pst = L - 60, L - 90
    p_site_m[rst - 1, 4] = 0.8
    p_site_m[pst - 1, 4] = 0.5
    s_seq_m, p_start_m, P_ex_m, P_cds_m = aus._strand_arrays(
        genomic, p_state_m, p_site_m, p_phase_m, "-", 0.5, 0.05)
    mm = aus.score_margin_pair("-", rst, pst, None, L, s_seq_m,
                               p_start_m, P_ex_m, P_cds_m, ("ATG",),
                               60, 15.0, 1e-3, 0.0)
    assert mm is not None
    assert mm["rs"] == mp["rs"] == 60
    assert mm["delta_site"] == mp["delta_site"]


def test_audit_score_margins_aggregate():
    """Aggregation: model_pref_true counts positive-margin fraction."""
    L = 300
    seq = list("T" * L)
    for pos in (60, 90):
        seq[pos:pos + 3] = list("ATG")
    seq = "".join(seq)
    p_state, p_site, p_phase = _toy_tracks(L, 45, 150, "+")
    p_site[60, 0] = 0.8
    p_site[90, 0] = 0.5
    shifted = [{"strand": "+", "stop": 150, "ref": [60, 150],
                "pred": [90, 150], "rstart": 60, "pstart": 90, "d": 30}]
    out = aus.audit_score_margins(seq, p_state, p_site, p_phase,
                                  shifted, [], ("ATG",))
    assert out["n"] == 1
    # coding exon segment + stronger ref site => margin favors ref
    assert out["model_pref_true"] == 1.0
    assert out["mean_delta_ex"] > 0
    assert out["mean_delta_site"] > 0


def test_audit_score_margins_clipping_counterfactual():
    """Saturated probs clip equally at eps=1e-3 but not at 1e-6."""
    L = 300
    seq = list("T" * L)
    for pos in (60, 90):
        seq[pos:pos + 3] = list("ATG")
    seq = "".join(seq)
    p_state, p_site, p_phase = _toy_tracks(L, 45, 150, "+")
    # both above 1 - 1e-3 -> clipped identical at eps_site; distinct raw
    p_site[60, 0] = 0.99995
    p_site[90, 0] = 0.9990
    shifted = [{"strand": "+", "stop": 150, "ref": [60, 150],
                "pred": [90, 150], "rstart": 60, "pstart": 90, "d": 30}]
    out = aus.audit_score_margins(seq, p_state, p_site, p_phase,
                                  shifted, [], ("ATG",))
    row = out["rows"][0]
    assert row["clipped"] is True
    # clipped: both collapse toward the same logit -> site margin ~0
    assert abs(row["delta_site"]) < 0.5
    # unclipped counterfactual recovers a positive site margin
    mg_nc = row["margin_nc"] - row["delta_ex"] - row["delta_prev"]
    assert mg_nc > row["delta_site"]
