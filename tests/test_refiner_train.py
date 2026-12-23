"""Regression tests for the v3 refiner training pipeline
(scripts/train_refiner.py, plan sec 5.1/5.2).

Covers: DistributedWeightedSampler determinism, CDS-stratified chunk
tagging, deterministic per-genome holdout (contig + span modes),
-100 padding masks, exact-pair/competing-start losses, binary site
targets, ST_RNA intergenic-only labeling, and v2/v3 checkpoint
round-trips incl. tfm_pos_enc. All CPU-only and fast."""

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SCRIPTS))

import torch  # noqa: E402

import train_refiner as tr  # noqa: E402
from omniphyl.refiner import (  # noqa: E402
    OmniPhylRefiner, save_refiner, load_refiner,
    ST_CDS_P, ST_CDS_M, ST_DUAL, ST_INT_P, ST_INT_M, ST_RNA,
    ST_INTERGENIC)

PASS = []
FAIL = []


def check(name, cond, info=None):
    (PASS if cond else FAIL).append(name)
    if not cond:
        raise AssertionError(f"{name}: {info}")


def mkitem(L, gid=0, cds_to=None, intron=None, pairs=None,
           compete=None):
    """Minimal training item: 9-tuple layout with sparse extras."""
    state = np.zeros(L, np.uint8)
    if cds_to is not None:
        state[:cds_to] = ST_CDS_P
    if intron is not None:
        s, e = intron
        state[s:e] = ST_INT_P
    sites = [(np.array([], dtype=int), np.array([]))
             for _ in range(8)]
    return ("ACGT" * (L // 4) + "A" * (L % 4), 30, state, sites,
            np.full(L, -1, np.int8), np.zeros(21, np.float32),
            np.zeros((17, 10), np.float32), gid,
            {"pairs": pairs or [], "compete": compete or []})


def test_sampler_determinism():
    print("[sampler determinism]")
    w = torch.rand(100, dtype=torch.double)
    s = tr.DistributedWeightedSampler(w, num_replicas=1, rank=0,
                                      seed=0)
    idx0 = list(iter(s))
    check("len matches", len(idx0) == 100 and len(s) == 100)
    s.set_epoch(1)
    idx1 = list(iter(s))
    check("epoch changes draw", idx0 != idx1)
    s.set_epoch(1)
    check("same epoch reproduces", list(iter(s)) == idx1)
    s2 = tr.DistributedWeightedSampler(w, num_replicas=2, rank=1,
                                       seed=0)
    check("ddp partition len", len(s2) == 50)
    idx2 = list(iter(s2))
    check("ddp indices in range", all(0 <= i < 100 for i in idx2))


def test_chunk_stratum_tagging():
    print("[stratum tagging]")
    L = 3000
    item = mkitem(L, cds_to=900, intron=(1000, 1600))
    ds = tr.RefinerChunks([item], chunk=1024, chunk_stride=768,
                          p_drop_s1=0.0)
    st = ds.chunk_stratum
    print("strata:", st)
    check("cds stratum present", "cds" in st, st)
    check("intergenic stratum present", "intergenic" in st, st)
    check("intron_only when no cds", "intron_only" in st, st)
    check("stratum count == chunks", len(st) == len(ds.chunks))


def test_epoch_seeded_dropout():
    print("[epoch-seeded dropout]")
    # direct RNG draw reproducibility: same (seed, epoch, idx) -> same
    # draw regardless of call order (worker partitioning invariance)
    r1 = np.random.default_rng(0 * 1_000_003 + 0 * 65_537 + 5).random()
    r2 = np.random.default_rng(0 * 1_000_003 + 0 * 65_537 + 5).random()
    check("same key same draw", r1 == r2)
    r3 = np.random.default_rng(0 * 1_000_003 + 1 * 65_537 + 5).random()
    check("epoch changes draw", r1 != r3)


def test_binary_site_targets():
    print("[binary site targets]")
    # one + transcript: exons (100,200),(300,400) -> start at 100,
    # donor at 200, acceptor at 299, stop at 397
    rows = [("tx1", "+", (100, 200)), ("tx1", "+", (300, 400))]
    state, site, phase = tr.build_refiner_labels(rows, 600)
    check("site values binary",
          set(np.unique(site)) <= {0.0, 1.0},
          np.unique(site))
    from omniphyl.refiner import S_START_P, S_STOP_P, S_DON_P, S_ACC_P
    check("start impulse at 100", site[S_START_P, 100] == 1.0)
    check("start exact 1bp", site[S_START_P].sum() == 1.0)
    check("donor impulse at 200", site[S_DON_P, 200] == 1.0)
    check("acceptor impulse at 299", site[S_ACC_P, 299] == 1.0)
    check("stop impulse at 397", site[S_STOP_P, 397] == 1.0)


def test_st_rna_intergenic_only():
    print("[ST_RNA intergenic only]")
    # intron from 200..300 inside the tx; an RNA interval overlapping
    # the intron must NOT overwrite ST_INT_P (B16 training half)
    rows = [("tx1", "+", (100, 200)), ("tx1", "+", (300, 400))]
    state, _site, _ph = tr.build_refiner_labels(
        rows, 600, rna_ivs=[(210, 250)])
    check("intron survives RNA overlap",
          (state[210:250] == ST_INT_P).all(),
          np.unique(state[210:250]))
    # genuinely intergenic RNA still labels
    state2, _s, _p = tr.build_refiner_labels(
        rows, 600, rna_ivs=[(500, 550)])
    check("intergenic RNA labels", (state2[500:550] == ST_RNA).all())
    # CDS-overlapping RNA must not overwrite CDS either
    state3, _s2, _p2 = tr.build_refiner_labels(
        rows, 600, rna_ivs=[(100, 150)])
    check("cds survives RNA overlap",
          (state3[100:150] == ST_CDS_P).all())


def test_intron_pairs():
    print("[intron pairs]")
    rows = [("tx1", "+", (100, 200)), ("tx1", "+", (300, 400))]
    pairs = tr._intron_pairs(rows)
    check("plus pair coords", pairs == [(200, 299, True)], pairs)
    rows_m = [("tx2", "-", (100, 200)), ("tx2", "-", (300, 400))]
    pairs_m = tr._intron_pairs(rows_m)
    # minus strand: donor at intron end-1 (=299), acceptor at intron
    # start (=200)
    check("minus pair coords", pairs_m == [(299, 200, False)], pairs_m)


def test_competing_starts():
    print("[competing starts]")
    # build an ORF: ATG at 0, another in-frame ATG at 30, stop codon
    # downstream; no upstream stop in window. rad=150 scan.
    seq = list("A" * 400)
    seq[0:3] = "ATG"
    seq[30:33] = "ATG"
    seq[90:93] = "TAA"   # in-frame stop downstream of both
    seq = "".join(seq)
    rows = [("tx1", "+", (0, 93))]
    comp = tr._competing_starts(seq, rows, {"ATG"}, {"TAA", "TAG",
                                                     "TGA"})
    check("one compete set", len(comp) == 1, comp)
    s0, cands, plus = comp[0]
    check("s0 is annotated start", s0 == 0, s0)
    check("both atgs compete", 0 in cands and 30 in cands, cands)
    check("no candidates past stop", max(cands) < 90, cands)
    # splice-donor termination: multi-exon gene, an ATG inside the
    # intron (past the first exon's donor) must NOT compete. first
    # exon ends at 93 (donor); intronic ATG at 120 in-frame with s0.
    seq2 = list("A" * 400)
    seq2[0:3] = "ATG"
    seq2[30:33] = "ATG"
    # no in-frame stop before the donor: without the cap the scan
    # would continue into the intron and collect the ATG at 120
    seq2[120:123] = "ATG"   # in-frame w/ s0=0, inside intron 93..300
    seq2 = "".join(seq2)
    rows2 = [("tx1", "+", (0, 93)), ("tx1", "+", (300, 390))]
    comp2 = tr._competing_starts(seq2, rows2, {"ATG"},
                                 {"TAA", "TAG", "TGA"})
    s0b, cands2, _p2 = comp2[0]
    check("intron atg excluded by donor cap",
          120 not in cands2 and 30 in cands2, cands2)


def test_loss_padded_and_sparse():
    print("[loss padded/sparse]")
    B, L = 2, 256
    torch.manual_seed(0)
    sl = torch.randn(B, 7, L, requires_grad=True)
    tl = torch.randn(B, 8, L, requires_grad=True)
    pl = torch.randn(B, 6, L, requires_grad=True)
    ys = torch.randint(0, 7, (B, L))
    ys[:, -32:] = -100
    yt = torch.zeros(B, 8, L)
    yt[:, 0, 30] = 1.0
    yt[:, 2, 60] = 1.0
    yt[:, 3, 119] = 1.0
    yph = torch.full((B, L), -100)
    pairs = [[(60, 119, True)], []]
    compete = [[(30, [30, 45, 90], True)], []]
    loss = tr.refiner_loss(sl, tl, pl, ys, yt, yph,
                           pairs=pairs, compete=compete)
    loss.backward()
    check("loss finite", bool(torch.isfinite(loss)), float(loss))
    # legacy fallback path still works
    loss2 = tr.refiner_loss(sl, tl, pl, ys, yt, yph)
    check("legacy fallback finite", bool(torch.isfinite(loss2)))
    # pair loss magnitude sane
    lp = tr._pair_loss_exact(tl.detach(), pairs,
                             (ys != -100).float())
    check("pair loss in [0,1]", 0.0 <= float(lp) <= 1.0, float(lp))
    # padded-pair exclusion: pair endpoint in -100 region is skipped
    pairs_pad = [[(60, 240, True)]]  # 240 is inside the -100 tail
    lp2 = tr._pair_loss_exact(tl.detach(), pairs_pad,
                              (ys != -100).float())
    check("padded pair skipped", float(lp2) == 0.0, float(lp2))


def test_nuc_counts_dual():
    print("[nuc_counts dual]")
    sl = torch.zeros(1, 7, 10)
    sl[0, ST_CDS_P] = 2.0
    ys = torch.full((1, 10), ST_INTERGENIC)
    ys[0, :4] = ST_DUAL
    ys[0, 8:] = -100
    tp, fp, fn = tr._nuc_counts(sl, ys)
    check("dual counts as cds truth", tp == 4, (tp, fp, fn))
    check("intergenic fp", fp == 4, (tp, fp, fn))
    check("padded excluded from fn", fn == 0, (tp, fp, fn))


def test_split_deterministic_holdout():
    print("[split deterministic holdout]")
    pairs = []
    for L, gid, cid in [(10000, 0, "c1"), (2000, 0, "c2"),
                        (8000, 1, "solo")]:
        pairs.append((mkitem(L, gid=gid), cid))
    trn, val = tr._split_items(pairs, [], [], 0.15, 0)
    val_lens = sorted(len(it[0]) for it in val)
    check("small contig held out", 2000 in val_lens, val_lens)
    solo_tr = [it for it in trn if len(it) > 9]
    solo_va = [it for it in val if len(it) > 9]
    check("single-contig in both pools",
          len(solo_tr) == 1 and len(solo_va) == 1)
    vs, ve = solo_tr[0][9]
    check("span is 10%", ve - vs == int(0.10 * 8000), (vs, ve))
    # reproducibility: same call -> same span
    trn2, val2 = tr._split_items(
        [(mkitem(8000, gid=1), "solo")], [], [], 0.15, 0)
    solo2 = [it for it in trn2 if len(it) > 9]
    check("span deterministic across calls",
          solo2[0][9] == (vs, ve), (solo2[0][9], (vs, ve)))
    # chunk filtering: train drops buffer chunks; val keeps overlaps
    ds_tr = tr.RefinerChunks(solo_tr, chunk=1024, chunk_stride=768,
                             p_drop_s1=0.0, val_mode=False)
    ds_va = tr.RefinerChunks(solo_va, chunk=1024, chunk_stride=768,
                             p_drop_s1=0.0, val_mode=True)
    tr_ovs = [c for c in ds_tr.chunks if c[1] < ve and c[2] > vs]
    check("train never overlaps span", len(tr_ovs) == 0, len(tr_ovs))
    check("val chunks exist", len(ds_va.chunks) > 0)
    check("val chunks all overlap span",
          all(c[1] < ve and c[2] > vs for c in ds_va.chunks))


def test_ckpt_roundtrip_v2_v3():
    print("[ckpt roundtrip v2/v3]")
    # v2-style geometry: no pos enc flag -> loads False, config False
    m2 = OmniPhylRefiner(hidden=96, dilations=(1, 2, 4, 8, 16, 32, 64,
                                               128),
                         rnn_pool=8, tfm_pool=64, tfm_layers=2,
                         nhead=4, n_phase=6)
    # v3 geometry: hidden 192, pos enc on
    m3 = OmniPhylRefiner(hidden=192,
                         dilations=(1, 2, 4, 8, 16, 32, 64, 128, 256),
                         rnn_pool=8, tfm_pool=64, tfm_layers=4,
                         nhead=6, n_phase=6, tfm_pos_enc=True)
    with tempfile.TemporaryDirectory() as td:
        for m, tag in ((m2, "v2"), (m3, "v3")):
            p = Path(td) / f"r_{tag}.pt"
            save_refiner(m, p)
            r = load_refiner(p)
            want = tag == "v3"
            check(f"{tag} pos_enc roundtrip",
                  r.tfm_pos_enc == want, r.tfm_pos_enc)
            x = torch.randn(1, 22, 2048)
            cond = torch.zeros(1, 21)
            with torch.no_grad():
                st, si, ph = r(x, cond)
            check(f"{tag} fwd shapes",
                  st.shape[-1] == 2048 and si.shape[-1] == 2048)
    # v3 forward with pos enc differs from without on same weights:
    # positional information must actually change attention behavior
    torch.manual_seed(0)
    a = OmniPhylRefiner(hidden=96, dilations=(1, 2), rnn_pool=8,
                        tfm_pool=64, tfm_layers=1, nhead=4,
                        n_phase=6, tfm_pos_enc=True)
    b = OmniPhylRefiner(hidden=96, dilations=(1, 2), rnn_pool=8,
                        tfm_pool=64, tfm_layers=1, nhead=4,
                        n_phase=6, tfm_pos_enc=False)
    b.load_state_dict(a.state_dict())
    x = torch.randn(1, 22, 512)
    cond = torch.zeros(1, 21)
    with torch.no_grad():
        sa = a(x, cond)[0]
        sb = b(x, cond)[0]
    check("pos enc changes output",
          not torch.allclose(sa, sb, atol=1e-5),
          float((sa - sb).abs().max()))
    # calibration constants serialize when present
    m3.train_site_pos_weight = 4.0
    m3.train_state_w = [1.0] * 7
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "r3c.pt"
        save_refiner(m3, p)
        r = load_refiner(p)
        check("pos_weight in ckpt", r.site_pos_weight == 4.0,
              r.site_pos_weight)
        check("state_w in ckpt", r.state_w == [1.0] * 7, r.state_w)


# ------------------------------------------------------ B19 equivalence --
# Reference implementations: verbatim copies of the pre-B19 Python-looped
# loss/metric functions. The vectorized replacements in train_refiner must
# match their values AND gradients on every input distribution below.

import torch.nn.functional as F  # noqa: E402


def _ref_pair_loss_exact(tl, pairs, valid):
    losses = []
    Lc = tl.shape[-1]
    for b, rows in enumerate(pairs):
        for d, a, plus in rows:
            if not (0 <= d < Lc and 0 <= a < Lc):
                continue
            if valid is not None and (
                    valid[b, d] == 0 or valid[b, a] == 0):
                continue
            don_ch = tr.S_DON_P if plus else tr.S_DON_M
            acc_ch = tr.S_ACC_P if plus else tr.S_ACC_M
            losses.append(1.0 - torch.sigmoid(tl[b, don_ch, d])
                          * torch.sigmoid(tl[b, acc_ch, a]))
    if not losses:
        return tl.sum() * 0.0
    return torch.stack(losses).mean()


def _ref_orf_start_loss(tl, compete):
    losses = []
    for b, rows in enumerate(compete):
        for s0, cands, plus in rows:
            if len(cands) < 2 or s0 not in cands:
                continue
            ch = tr.S_START_P if plus else tr.S_START_M
            idx = torch.tensor(sorted(cands), device=tl.device)
            logits = tl[b, ch, idx][None]
            tgt = int(sorted(cands).index(s0))
            losses.append(F.cross_entropy(
                logits, torch.tensor([tgt], device=tl.device)))
    if not losses:
        return tl.sum() * 0.0
    return torch.stack(losses).mean()


def _ref_peak_loss(tl, y_site, half=6):
    losses = []
    for b in range(tl.shape[0]):
        for ch in range(tr.N_SITES):
            for p in (y_site[b, ch] > 0.5).nonzero()[:, 0]:
                p = int(p)
                lo = max(0, p - half)
                hi = min(tl.shape[-1], p + half + 1)
                if hi - lo < 3:
                    continue
                tgt = int(y_site[b, ch, lo:hi].argmax())
                losses.append(F.cross_entropy(
                    tl[b, ch, lo:hi][None],
                    torch.tensor([tgt], device=tl.device)))
    if not losses:
        return tl.sum() * 0.0
    return torch.stack(losses).mean()


def _ref_peak_acc(tl, y_site, half=6):
    p = torch.sigmoid(tl)
    n = ok = 0
    for b in range(tl.shape[0]):
        for ch in range(tr.N_SITES):
            for pos in (y_site[b, ch] > 0.5).nonzero()[:, 0]:
                pos = int(pos)
                lo = max(0, pos - half)
                hi = min(p.shape[-1], pos + half + 1)
                n += 1
                ok += int(int(p[b, ch, lo:hi].argmax()) + lo == pos)
    return ok / max(n, 1)


def _ref_start_compete_acc(tl, compete):
    n = ok = 0
    for b, rows in enumerate(compete):
        for s0, cands, plus in rows:
            if len(cands) < 2 or s0 not in cands:
                continue
            ch = tr.S_START_P if plus else tr.S_START_M
            idx = sorted(cands)
            am = int(torch.tensor(
                [float(tl[b, ch, c]) for c in idx]).argmax())
            n += 1
            ok += int(idx[am] == s0)
    return ok / max(n, 1)


def _rand_inputs(seed, B=3, L=320, n_site=6, n_pair=4, n_comp=4):
    """Randomized loss inputs incl. chunk-edge sites, padded tails,
    ragged competing sets and out-of-bounds pairs."""
    g = torch.Generator().manual_seed(seed)
    tl = torch.randn(B, 8, L, generator=g)
    y_site = torch.zeros(B, 8, L)
    rng = np.random.default_rng(seed)
    for b in range(B):
        for ch in range(8):
            k = rng.integers(1, n_site + 1)
            # positions biased toward the edges: exercises the
            # truncated-window equivalence paths
            pos = np.concatenate([
                rng.integers(0, 10, size=max(k // 2, 1)),
                rng.integers(10, L, size=max(k - k // 2, 1))])
            y_site[b, ch, pos] = 1.0
    valid = torch.ones(B, L)
    valid[:, -20:] = 0.0  # padded tail
    pairs, compete = [], []
    for b in range(B):
        pr = []
        for _i in range(n_pair):
            d = int(rng.integers(0, L - 60))
            a = d + int(rng.integers(35, 60))
            if rng.random() < 0.25:
                a = L - 5  # inside padding -> must be excluded
            if rng.random() < 0.15:
                a = L + 40  # out of chunk -> dropped at flatten time
            pr.append((d, a, bool(rng.random() < 0.5)))
        pairs.append(pr)
        cr = []
        for _i in range(n_comp):
            s0 = int(rng.integers(30, L - 60))
            extra = sorted(s0 + 3 * int(x)
                           for x in rng.integers(1, 30,
                                                 size=int(
                                                     rng.integers(1, 4))))
            extra = [x for x in extra if x < L]
            cands = sorted({s0} | set(extra))
            cr.append((s0, cands, bool(rng.random() < 0.5)))
        # degenerate rows the filters must drop
        cr.append((5, [5], True))            # len < 2
        cr.append((999, [5, 8], True))       # s0 not in cands
        compete.append(cr)
    return tl, y_site, valid, pairs, compete


def test_b19_loss_equivalence():
    print("[B19 loss equivalence]")
    import torch.nn.functional as F
    for seed in range(4):
        tl, y_site, valid, pairs, compete = _rand_inputs(seed)
        for name, new_fn, ref_fn, args in (
            ("pair", tr._pair_loss_exact, _ref_pair_loss_exact,
             (pairs, valid)),
            ("orf_start", tr._orf_start_loss, _ref_orf_start_loss,
             (compete,)),
            ("peak", tr._peak_loss, _ref_peak_loss, (y_site,)),
        ):
            t1 = tl.clone().requires_grad_(True)
            t2 = tl.clone().requires_grad_(True)
            v_new = new_fn(t1, *args)
            v_ref = ref_fn(t2, *args)
            check(f"{name} value seed{seed}",
                  torch.allclose(v_new, v_ref, atol=1e-5),
                  (float(v_new), float(v_ref)))
            v_new.backward()
            v_ref.backward()
            check(f"{name} grad seed{seed}",
                  torch.allclose(t1.grad, t2.grad, atol=1e-4),
                  float((t1.grad - t2.grad).abs().max()))
    # empty-input fallbacks are exactly 0.0
    tl0 = torch.randn(1, 8, 64, requires_grad=True)
    check("pair empty fallback zero",
          float(tr._pair_loss_exact(tl0, [[]], torch.ones(1, 64))) == 0.0)
    check("orf empty fallback zero",
          float(tr._orf_start_loss(tl0, [[]])) == 0.0)
    check("peak empty fallback zero",
          float(tr._peak_loss(tl0, torch.zeros(1, 8, 64))) == 0.0)
    # all-pairs-padded fallback is exactly 0.0 (regression: the
    # masked-mean denominator clamp must not manufacture nonzero loss)
    v0 = torch.ones(1, 64)
    v0[0, :] = 0.0
    lp = tr._pair_loss_exact(tl0, [[(10, 40, True)]], v0)
    check("pair all-padded zero", float(lp) == 0.0, float(lp))


def test_b19_metric_equivalence():
    print("[B19 metric equivalence]")
    for seed in range(4):
        tl, y_site, valid, pairs, compete = _rand_inputs(seed)
        a_new = tr._peak_acc(tl, y_site)
        a_ref = _ref_peak_acc(tl, y_site)
        check(f"peak_acc seed{seed}", abs(a_new - a_ref) < 1e-6,
              (a_new, a_ref))
        c_new = tr._start_compete_acc(tl, compete)
        c_ref = _ref_start_compete_acc(tl, compete)
        check(f"compete_acc seed{seed}", abs(c_new - c_ref) < 1e-6,
              (c_new, c_ref))
    # determinism check on ties: flat logits -> argmax picks first
    # scan position in both implementations
    tl = torch.zeros(1, 8, 100)
    ys = torch.zeros(1, 8, 100)
    ys[0, 0, 50] = 1.0
    check("peak_acc tie order",
          tr._peak_acc(tl, ys) == _ref_peak_acc(tl, ys))


def test_rank_shard_sampler():
    print("[rank shard sampler]")
    s0 = tr.RankShardSampler(10, 2, 0)
    s1 = tr.RankShardSampler(10, 2, 1)
    check("shard disjoint union",
          sorted(list(s0) + list(s1)) == list(range(10)))
    check("shard strided order", list(s0) == [0, 2, 4, 6, 8], list(s0))
    check("shard uneven split",
          list(tr.RankShardSampler(7, 3, 2)) == [2, 5])
    check("shard len", len(tr.RankShardSampler(10, 2, 1)) == 5)


def test_split_holdout_cap():
    print("[split holdout cap]")
    # a genome whose contigs are 45/55% of its bases: the smallest
    # >=10% contig exceeds the 20% cap, so the holdout must fall back
    # to a contiguous 10% span -- most of BOTH contigs stays in train
    L1, L2 = 4500, 5500
    it1 = mkitem(L1, gid=0, cds_to=2000)
    it2 = mkitem(L2, gid=0, cds_to=2000)
    # (item, group) pairs: two contigs in one genome, fwd only for
    # test simplicity
    tr_pairs = [(it1, "c1"), (it2, "c2")]
    trn, val = tr._split_items(tr_pairs, [], set(), 0.1, 0)
    check("capped holdout keeps contigs in train",
          len(trn) == 2 and len(val) == 1, (len(trn), len(val)))
    # val item must carry the span annotation at index 9
    check("span annotated on val item",
          len(val[0]) >= 10 and isinstance(val[0][-1], tuple),
          val[0][-1] if len(val[0]) >= 10 else None)
    # a genome with one small contig (15%) among several large ones:
    # small contig is under the cap -> whole-contig holdout as before
    small = mkitem(1500, gid=1, cds_to=600)
    bigs = [mkitem(3000, gid=1, cds_to=1200) for _ in range(3)]
    pairs2 = [(small, "s")] + [(b, f"big{i}") for i, b in
                               enumerate(bigs)]
    trn2, val2 = tr._split_items(pairs2, [], set(), 0.1, 0)
    check("small contig whole-holdout",
          len(val2) == 1 and len(trn2) == 3,
          (len(trn2), len(val2)))
    check("whole-contig val items unspanned",
          len(val2[0]) < 10 or not isinstance(val2[0][-1], tuple)
          or val2[0] is small, "spanned")


if __name__ == "__main__":
    for f in list(sys.modules[__name__].__dict__.values()):
        if callable(f) and getattr(f, "__name__", "").startswith(
                "test_"):
            f()
    print(f"{len(PASS)} passed, {len(FAIL)} failed")
