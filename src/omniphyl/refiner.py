"""Stage-2 neural boundary refiner (OmniPhylRefiner).

A small (~0.6M-param) per-nucleotide refiner conditioned on Stage-1
OmniPhyl bin tracks plus a contig-level clade vector (FiLM). Emits
base-exact state posteriors -- intergenic / CDS+- / intron+- /
rna / dual -- and 8 boundary-site channels (start/stop/donor/acceptor
per strand), decoded by a strand-normalized semi-Markov exon-chain
search into the same gene dicts as ``annotate._decode_genes``.

Spec: docs/neural-refiner-plan.md.
"""
from __future__ import annotations

import bisect
import heapq
import math
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .annotate import (ContigResult, _coding_track, _fused_cscore,
                       _spliced, _exon_frames, _nonoverlap_select,
                       _intron_prior, STOPS)
from .encode import BASE2DIGIT
from .io import revcomp
from .model import RANKS

# ------------------------------------------------------------- spec ----

CHUNK = 32768
CHUNK_STRIDE = 24576
N_CHANNELS = 22
N_COND = 21
N_STATES = 7
N_SITES = 8
N_PHASE = 6                   # codon phase 0/1/2 x strand
# v1 checkpoints predate chunked-track config; they are always
# replayed at their original geometry
V1_CHUNK, V1_CHUNK_STRIDE = 8192, 6144

# state posteriors (strand-normalized on -)
ST_INTERGENIC = 0
ST_CDS_P = 1
ST_INT_P = 2
ST_CDS_M = 3
ST_INT_M = 4
ST_RNA = 5
ST_DUAL = 6

# site channels: 0-3 + strand, 4-7 - strand (start/stop/donor/acceptor)
S_START_P, S_STOP_P, S_DON_P, S_ACC_P = 0, 1, 2, 3
S_START_M, S_STOP_M, S_DON_M, S_ACC_M = 4, 5, 6, 7

# Decoder tuning gates, kept as module constants so held-out-genome
# calibration sweeps can monkeypatch them without forking the code.
# Defaults reproduce production behaviour.
DEC_RUN_PINT = 0.15      # p_int floor anchoring an intronic state run
DEC_RUN_RATIO = 0.35     # run positions also need p_int >= ratio*p_cds
DEC_RUN_PEAK = 0.25      # a run must reach this p_int to seed candidates
DEC_PAIR_LL = -3.0       # minimum (donor,acceptor) pair score
DEC_FALLBACK_LEN = 0     # extra acceptor horizon for the site-maxima
                         # fallback when no state run exists; 0 = legacy
                         # (only introns of ~min_intron..min_intron+15
                         # are reachable through the fallback)
DEC_MIN_EXON = 9         # micro-exon floor: an intron-run dip shorter
                         # than this cannot be a real exon separating
                         # two introns (was implicitly min_intron=35,
                         # which fused runs across micro-exons)
DEC_BRIDGE_PINT = 0.15   # mean intron posterior over a locus gap that
                         # bridges two adjacent loci (long introns
                         # whose state signal decays mid-span split a
                         # gene into two loci otherwise)
DEC_W_FRAME = 0.3        # Stage-1 p_frame weight in _refiner_orfs
                         # eff_frame when the v2 phase head is present

# Exact Bayes unweighting for train_refiner.py training-loss priors:
# STATE_W = [intergenic, CDS+, int+, CDS-, int-, rna, dual]
# SITE_POS_WEIGHT = 12.0 in focal BCE (train_refiner.py:449).
VIT_STATE_W = (1.0, 1.5, 2.5, 1.5, 2.5, 1.0, 2.0)
VIT_SITE_POS_WEIGHT = 12.0
VIT_EPS_STATE = 0.05
VIT_EPS_SITE = 1e-3
VIT_W_SITE = 15.0
VIT_W_PHASE = 0.5
VIT_PEN_GENE = -45.0
VIT_PEN_INTRON = -25.0
VIT_PEAK_RATIO = 0.75
VIT_PEAK_RAD = 4
VIT_ACTIVE_THR = 0.10
VIT_MAX_PROK_OV = 60
VIT_MAX_INTRON_CDS_BP = 300

METAZOAN_PHYLA = frozenset({
    "chordata", "arthropoda", "nematoda", "mollusca", "annelida",
    "platyhelminthes", "cnidaria", "echinodermata", "porifera",
    "nemertea", "rotifera", "bryozoa", "brachiopoda", "ctenophora",
    "tardigrada", "onychophora", "priapulida", "kinorhyncha"})


def clade_max_intron(res) -> int:
    """Clade-conditioned intron length cap.

    Metazoan genes carry introns well past 10 kb (Drosophila/human
    extremes reach ~100 kb); protist/fungal genomes rarely exceed a
    few kb; bacteria/archaea/viruses essentially never splice beyond
    operon gaps. A single global cap either truncates real metazoan
    introns or floods prokaryotic loci with absurd candidates.
    """
    names = getattr(getattr(res, "taxon", None), "names", {}) or {}
    dom = names.get("domain", "")
    if dom in ("Bacteria", "Archaea", "Viruses"):
        return 5_000
    if names.get("phylum", "").lower() in METAZOAN_PHYLA:
        return 50_000
    return 15_000


def _chunk_starts(L: int, chunk: int = CHUNK,
                  stride: int = CHUNK_STRIDE) -> list[int]:
    """Overlapping chunk offsets covering [0, L)."""
    if L <= chunk:
        return [0]
    starts = list(range(0, L - chunk + 1, stride))
    if starts[-1] != L - chunk:
        starts.append(L - chunk)
    return starts


# --------------------------------------------------------- features ----

def _interp_track(track: np.ndarray, lo: int, hi: int,
                  B: int) -> np.ndarray:
    """Linear interpolation of per-bin track values to per-base over
    [lo, hi). Bin centers sit at b*B + B/2; np.interp clamps at the
    edges. Handles [nbins] and [nbins, C] (returns [L] or [L, C])."""
    nb = track.shape[0]
    xc = np.arange(nb) * B + B / 2.0
    xb = np.arange(lo, hi) + 0.5
    if track.ndim == 1:
        return np.interp(xb, xc, track.astype(np.float64)).astype(
            np.float32)
    return np.stack([np.interp(xb, xc, track[:, c].astype(np.float64))
                     for c in range(track.shape[1])],
                    axis=1).astype(np.float32)


def _stage1_tracks(res: ContigResult,
                   w_ev: float = 0.25) -> np.ndarray:
    """(n_bins, 17) track stack for input channels 5..21, shared by
    every chunk of a contig. The fused-coding and tanh transforms are
    O(n_bins) over the whole contig, so callers iterating chunks must
    precompute this once and pass it to build_refiner_inputs -- the
    per-chunk cost is then only the O(chunk) interpolation."""
    return np.column_stack([
        _coding_track(res),            # 5
        np.clip(_fused_cscore(res, w_ev), 0.0, 1.0),  # 6
        res.p_boundary,                # 7
        res.p_frame,                   # 8-15
        np.tanh(res.b_tracks),         # 16-19
        res.dtilde,                    # 20
        np.tanh(res.e_lex),            # 21
    ])


def build_refiner_inputs(seq: str, res: ContigResult, lo: int, hi: int,
                         w_ev: float = 0.25,
                         tracks: np.ndarray | None = None,
                         bin_width: int | None = None
                         ) -> np.ndarray:
    """(22, L) float32 input tensor for slice seq[lo:hi].

    Channels:
      0-3   one-hot ACGT (0.25 uniform on N/ambiguous)
      4     ambiguous-base mask
      5     p_coding (region head or raw)
      6     cscore (evidence-fused coding score)
      7     p_boundary
      8-15  p_frame; + channels (8-10) and - channels (11-13) rotated
            by lo % 3 so channel 8+f is always the CHUNK-LOCAL frame
            f = (x - lo) % 3
      16-19 tanh(b_tracks)  [start, stop, donor/acceptor impulses]
      20    dtilde (evidence coverage)
      21    tanh(e_lex) (evidence endpoints)
    """
    L = hi - lo
    x = np.zeros((N_CHANNELS, L), np.float32)
    codes = BASE2DIGIT[np.frombuffer(
        seq[lo:hi].encode("ascii", "replace"), dtype=np.uint8)]
    valid = codes >= 0
    x[0:4] = 0.25
    x[codes[valid], np.flatnonzero(valid)] = 1.0
    x[4] = (~valid).astype(np.float32)

    if tracks is None:
        tracks = _stage1_tracks(res, w_ev)
    B = res.bin_width if res is not None else bin_width
    x[5:] = _interp_track(tracks, lo, hi, B).T
    rot = lo % 3
    if rot:
        # p_frame channel g encodes global frame x % 3 == g; after a
        # chunk offset the same bases carry local frame (x-lo) % 3,
        # so roll + and - frame groups down by rot.
        x[8:11] = np.roll(x[8:11], -rot, axis=0)
        x[11:14] = np.roll(x[11:14], -rot, axis=0)
    return x


# Conditioning modes -- which parts of the 21-dim cond vector the
# FiLM blocks actually see, stored in the ckpt config and applied
# consistently at train AND inference time:
#   full       all 21 dims (original behaviour)
#   reduced    dims 8 (contig GC) and 12:21 (per-rank confidence,
#              resolved depth, OOD) zeroed. On the 8-genome v5 corpus
#              these leaked genome identity: only pf3d7 and lmajor had
#              depth >= 0.86, so FiLM routed unseen high-depth +
#              moderate-GC contigs (e.g. P. vivax) onto the
#              near-intronless L. major behaviour and suppressed the
#              intron-state head contig-wide. Local GC/composition is
#              already visible in the ACGT channels; the model does
#              not need a contig-level copy.
#   none       all zeros -- ablation: refiner without contig-level
#              conditioning (film bias is still learned globally).
#   regularize full vector at build time; RefinerChunks applies
#              dropout/jitter during training only, so inference sees
#              the untouched full vector. Treated as full here.
COND_MODES = ("full", "reduced", "none", "regularize")


def apply_cond_mode(cond: np.ndarray, mode: str = "full") -> np.ndarray:
    """Return the cond vector as the FiLM blocks should see it for
    ``mode``. Always returns a new array; unknown modes fall back to
    the full vector so older checkpoints stay compatible."""
    c = cond.copy()
    if mode == "none":
        c[:] = 0.0
    elif mode == "reduced":
        c[8] = 0.0
        c[12:] = 0.0
    return c


def build_contig_cond(res: ContigResult, seq: str,
                      gcode: int = 1) -> np.ndarray:
    """(21,) float32 clade/contig-conditioning vector (FiLM input).

    0-3   domain one-hot (Euk/Bact/Arch/Vir) scaled by call confidence
    4     mean coding mass      5  coding fraction >= 0.5
    6     max-frame share on coding bins
    7     mean splice-impulse mass on coding bins
    8     contig GC             9  non-standard genetic code
    10    evidence present      11 log10(length)/7
    12-18 per-rank resolution confidence (Stage-1 path_conf over
          domain..species) -- HOW DEEP the base model resolved, not
          what it called (name identity would just memorize the
          training genomes)
    19    resolved depth: (deepest confident rank index + 1) / 7
    20    p_ood mass at the deepest resolved rank
    """
    cond = np.zeros(N_COND, np.float32)
    tax = getattr(res, "taxon", None)
    names = getattr(tax, "names", None) or {}
    conf = getattr(tax, "path_conf", None) or {}
    dom_w = float(conf.get("domain", 0.0)) or 0.25
    for i, d in enumerate(("Eukaryota", "Bacteria", "Archaea",
                           "Viruses")):
        if names.get("domain") == d:
            cond[i] = dom_w
    if not cond[:4].any():
        cond[:4] = 0.25
    coding = _coding_track(res)
    cond[4] = float(coding.mean())
    cod_bins = coding >= 0.5
    cond[5] = float(cod_bins.mean())
    if res.p_frame[:, :6].sum() > 0 and cod_bins.any():
        cond[6] = float(res.p_frame[cod_bins, :6].max(1).mean())
        cond[7] = float(np.tanh(
            res.b_tracks[cod_bins, 2:4].sum(1)).mean())
    su = seq.upper()
    cond[8] = (su.count("G") + su.count("C")) / max(len(su), 1)
    cond[9] = 0.0 if gcode in (1, 11) else 1.0
    cond[10] = 1.0 if len(res.dtilde) and float(res.dtilde.max()) > 0 \
        else 0.0
    cond[11] = min(1.0, math.log10(max(res.length, 100)) / 7.0)
    for i, r in enumerate(RANKS):
        cond[12 + i] = float(conf.get(r, 0.0))
    dr = getattr(tax, "deepest_rank", None)
    if dr in RANKS:
        cond[19] = (RANKS.index(dr) + 1) / len(RANKS)
        cond[20] = float(
            (getattr(tax, "p_ood", None) or {}).get(dr, 0.0))
    return cond


# ------------------------------------------------------------- model ---

class RefinerResBlock(nn.Module):
    """Dilated conv block with FiLM conditioning on the clade vector."""

    def __init__(self, channels: int, dilation: int, cond_dim: int,
                 p_drop: float = 0.1):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 7,
                              padding=3 * dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, channels)
        self.film = nn.Linear(cond_dim, 2 * channels)
        self.out = nn.Conv1d(channels, channels, 1)
        self.drop = nn.Dropout(p_drop)

    def forward(self, h, cond):
        gamma, beta = self.film(cond)[:, :, None].chunk(2, dim=1)
        z = self.norm(self.conv(h))
        z = (1.0 + gamma) * z + beta
        z = self.drop(F.gelu(z))
        return h + self.out(z)


class OmniPhylRefiner(nn.Module):
    """Per-nucleotide Stage-2 refiner.

    stem(22->96) -> FiLM-conditioned dilated res blocks -> two-scale
    pyramid: BiGRU at ``rnn_pool``x downsample + Transformer encoder at
    ``tfm_pool``x downsample -> linear upsample + residual add ->
    per-base heads: state softmax [7], boundary-site logits [8],
    codon-phase logits [6] (when ``n_phase`` > 0).

    Constructor defaults reproduce the v1 graph (6 blocks d=1..32, 4x
    BiGRU, no transformer, no phase head) so older checkpoints rebuild
    exactly; v2 geometry arrives through the checkpoint config
    (``dilations=(1..128)``, ``rnn_pool=8``, ``tfm_pool=64``,
    ``tfm_layers=2``, ``n_phase=6``).
    """

    def __init__(self, c_in: int = N_CHANNELS, cond_dim: int = N_COND,
                 hidden: int = 96, n_states: int = N_STATES,
                 n_sites: int = N_SITES, n_phase: int = 0,
                 dilations=(1, 2, 4, 8, 16, 32), rnn_pool: int = 4,
                 tfm_pool: int = 64, tfm_layers: int = 0,
                 nhead: int = 4, tfm_pos_enc: bool = False):
        super().__init__()
        self.dilations = tuple(dilations)
        self.rnn_pool = int(rnn_pool)
        self.tfm_pool = int(tfm_pool)
        self.tfm_layers = int(tfm_layers)
        self.nhead = int(nhead)
        self.n_phase = int(n_phase)
        self.stem = nn.Sequential(
            nn.Conv1d(c_in, hidden, 7, padding=3),
            nn.GroupNorm(8, hidden), nn.GELU())
        self.blocks = nn.ModuleList(
            RefinerResBlock(hidden, d, cond_dim)
            for d in self.dilations)
        self.rnn = nn.GRU(hidden, hidden, batch_first=True,
                          bidirectional=True)
        self.rnn_proj = nn.Linear(2 * hidden, hidden)
        self.tfm_pos_enc = bool(tfm_pos_enc)
        self.tfm = None
        if self.tfm_layers:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden, nhead=self.nhead,
                dim_feedforward=4 * hidden, batch_first=True,
                norm_first=True, activation="gelu")
            self.tfm = nn.TransformerEncoder(
                layer, num_layers=self.tfm_layers)
        self.head_state = nn.Conv1d(hidden, n_states, 1)
        self.head_site = nn.Conv1d(hidden, n_sites, 3, padding=1)
        self.head_phase = (nn.Conv1d(hidden, n_phase, 1)
                           if n_phase else None)

    def forward(self, x, cond):
        h = self.stem(x)                              # [B, C, L]
        for blk in self.blocks:
            h = blk(h, cond)
        L = h.shape[-1]
        # two-scale context pyramid: mid-scale BiGRU captures
        # exon/intron-length context; the coarse transformer scale
        # spans gene-length context a 32k chunk's conv stack cannot
        # B15: right-pad (replicate) to a multiple of each pool size so
        # non-divisible tails are not silently dropped and short contigs
        # (L < pool) do not crash; interpolate back to the padded length
        # and slice. Bit-identical when L % pool == 0 (full 32k chunks).
        L_pad = math.ceil(L / self.rnn_pool) * self.rnn_pool
        hp = F.pad(h, (0, L_pad - L), mode="replicate") \
            if L_pad != L else h
        z = F.avg_pool1d(hp, self.rnn_pool, self.rnn_pool)
        z, _ = self.rnn(z.transpose(1, 2))
        z = self.rnn_proj(z).transpose(1, 2)
        zup = F.interpolate(z, size=L_pad, mode="linear",
                            align_corners=False)
        h = h + zup[:, :, :L]
        if self.tfm is not None:
            L_pad = math.ceil(L / self.tfm_pool) * self.tfm_pool
            hp = F.pad(h, (0, L_pad - L), mode="replicate") \
                if L_pad != L else h
            t = F.avg_pool1d(hp, self.tfm_pool, self.tfm_pool)
            t = t.transpose(1, 2)                       # [B, T, C]
            if self.tfm_pos_enc:
                # sinusoidal PE (v3): attention is permutation-invariant,
                # so without positional information the transformer
                # cannot tell exon order along a multi-gene chunk.
                # Buffer-free so variable T needs no max-len table.
                T, C = t.shape[1], t.shape[2]
                pos = torch.arange(T, device=t.device,
                                   dtype=t.dtype)[:, None]
                div = torch.exp(
                    torch.arange(0, C, 2, device=t.device,
                                 dtype=t.dtype)
                    * (-math.log(10000.0) / C))
                pe = torch.zeros(T, C, device=t.device, dtype=t.dtype)
                pe[:, 0::2] = torch.sin(pos * div)
                pe[:, 1::2] = torch.cos(
                    pos * div[:pe[:, 1::2].shape[1]])
                t = t + pe[None]
            t = self.tfm(t).transpose(1, 2)
            tup = F.interpolate(t, size=L_pad, mode="linear",
                                align_corners=False)
            h = h + tup[:, :, :L]
        pl = (self.head_phase(h) if self.head_phase is not None
              else None)
        return self.head_state(h), self.head_site(h), pl


def refiner_config(refiner: OmniPhylRefiner) -> dict:
    """Checkpoint config describing this instance's full geometry.
    Shared by save_refiner and train_refiner's Stage-1 bundle path so
    the two serialization formats can never drift apart."""
    return {"c_in": N_CHANNELS, "cond_dim": N_COND,
            "hidden": refiner.head_state.in_channels,
            "n_states": refiner.head_state.out_channels,
            "n_sites": refiner.head_site.out_channels,
            "n_phase": refiner.n_phase,
            "dilations": list(refiner.dilations),
            "rnn_pool": refiner.rnn_pool,
            "tfm_pool": refiner.tfm_pool,
            "tfm_layers": refiner.tfm_layers,
            "nhead": refiner.nhead,
            "tfm_pos_enc": bool(getattr(refiner, "tfm_pos_enc", False)),
            "chunk": getattr(refiner, "chunk", CHUNK),
            "chunk_stride": getattr(refiner, "chunk_stride",
                                    CHUNK_STRIDE),
            "cond_mode": getattr(refiner, "cond_mode", "full"),
            # v3 decoder calibration constants: written by
            # train_refiner from the training-time loss weights;
            # absent for v1/v2 checkpoints, whose decode falls back
            # to the VIT_* module constants
            **({"site_pos_weight": refiner.train_site_pos_weight}
               if hasattr(refiner, "train_site_pos_weight") else {}),
            **({"state_w": list(refiner.train_state_w)}
               if hasattr(refiner, "train_state_w") else {})}


def save_refiner(refiner: OmniPhylRefiner, path, extra: dict = None):
    """Serialize with full geometry so the checkpoint replays on any
    hardware: unwrapped float32 weights + JSON-primitive config only."""
    torch.save({"format": "omniphyl-refiner-v2",
                "model": {k: v.detach().cpu().float()
                          for k, v in refiner.state_dict().items()},
                "config": refiner_config(refiner),
                **(extra or {})}, path)


def load_refiner(source, device: str = "cpu") -> OmniPhylRefiner:
    """Load a refiner from a .pt file path, or from a checkpoint dict
    containing a ``"refiner"`` key (bundled in a Stage-1 ckpt)."""
    ck = (torch.load(source, map_location="cpu", weights_only=False)
          if isinstance(source, (str, Path)) else source)
    if "refiner" in ck:
        ck = ck["refiner"]
    cfg = ck.get("config", {})
    v1 = ck.get("format", "omniphyl-refiner-v1") == \
        "omniphyl-refiner-v1"
    ref = OmniPhylRefiner(**{k: cfg[k] for k in
                             ("c_in", "cond_dim", "hidden", "n_states",
                              "n_sites", "n_phase", "dilations",
                              "rnn_pool", "tfm_pool", "tfm_layers",
                              "nhead", "tfm_pos_enc") if k in cfg})
    ref.load_state_dict(ck["model"])
    ref.cond_mode = cfg.get("cond_mode", "full")
    # decoder calibration constants travel with the checkpoint (v3+);
    # absent in v1/v2 -> decode falls back to the VIT_* module constants
    ref.state_w = cfg.get("state_w")
    ref.site_pos_weight = cfg.get("site_pos_weight")
    ref.chunk = int(cfg.get("chunk", V1_CHUNK if v1 else CHUNK))
    ref.chunk_stride = int(cfg.get(
        "chunk_stride", V1_CHUNK_STRIDE if v1 else CHUNK_STRIDE))
    return ref.to(device).eval()


@torch.no_grad()
def refiner_tracks(refiner: OmniPhylRefiner, seq: str,
                   res: ContigResult, w_ev: float = 0.25,
                   gcode: int = 1, device: str = "cpu",
                   batch_size: int = 8, zero_s1: bool = False,
                   return_logits: bool = False):
    """Slide the refiner over a contig in checkpoint-configured
    chunks (v2: 32768 bp / stride 24576; v1 ckpts replay at
    8192/6144), blending overlaps with a raised-cosine taper.
    Returns (p_state [L,7], p_site [L,8], p_phase [L,6] or None).

    ``zero_s1`` (diagnostic probe): zero input channels 5..19 -- all
    Stage-1-derived tracks (p_coding, cscore, p_boundary, p_frame,
    b_tracks) -- while keeping the evidence channels 20/21 (dtilde,
    e_lex), to measure how much the refiner relies on Stage-1 signal.
    Sites are blended in logit space and converted once at the end
    (B9): averaging post-sigmoid probabilities destroys the ranking
    between saturated sites (true-site logit ~12 vs decoy ~7 both
    saturate to p~1.0), while logit averaging preserves it.
    ``return_logits`` additionally returns the cosine-blended raw
    boundary-site logits [L,8]. When set the return value is a
    4-tuple (p_state, p_site, p_phase, site_logits)."""
    L = len(seq)
    cond_np = apply_cond_mode(build_contig_cond(res, seq, gcode),
                              getattr(refiner, "cond_mode", "full"))
    # older checkpoints carry a smaller cond_dim -- new dims are
    # appended at the end, so a plain prefix slice stays compatible
    exp = refiner.blocks[0].film.in_features
    cond = torch.from_numpy(cond_np[:exp])[None].to(device)
    chunk = getattr(refiner, "chunk", CHUNK)
    stride = getattr(refiner, "chunk_stride", CHUNK_STRIDE)
    starts = _chunk_starts(L, chunk, stride)
    has_phase = getattr(refiner, "head_phase", None) is not None
    p_state = np.zeros((L, N_STATES), np.float64)
    p_site = np.zeros((L, N_SITES), np.float64)
    p_phase = np.zeros((L, N_PHASE), np.float64) if has_phase else None
    wsum = np.zeros(L, np.float64)
    tr = _stage1_tracks(res, w_ev)
    if zero_s1:
        # track columns 0..14 feed input channels 5..19 (Stage-1
        # tracks); columns 15/16 (dtilde, e_lex -> channels 20/21)
        # are evidence coverage, not Stage-1 neural outputs.
        tr = tr.copy()
        tr[:, :15] = 0.0
    for i in range(0, len(starts), batch_size):
        batch = starts[i:i + batch_size]
        xs = np.stack([build_refiner_inputs(
            seq, res, a, min(a + chunk, L), w_ev,
            tracks=tr) for a in batch])
        sl, tl, pl = refiner(torch.from_numpy(xs).to(device),
                             cond.repeat(len(batch), 1))
        ps = torch.softmax(sl.float(), 1).cpu().numpy()
        lt = tl.float().cpu().numpy()
        pp = (torch.softmax(pl.float(), 1).cpu().numpy()
              if pl is not None else None)
        for k, (a, p_s, p_t) in enumerate(zip(batch, ps, lt)):
            n = p_s.shape[-1]
            w = np.clip(np.sin(np.pi * np.arange(n)
                               / max(n - 1, 1)), 1e-3, 1.0) ** 2
            p_state[a:a + n] += w[:, None] * p_s.T
            p_site[a:a + n] += w[:, None] * p_t.T
            if pp is not None:
                p_phase[a:a + n] += w[:, None] * pp[k].T
            wsum[a:a + n] += w
    if p_phase is not None:
        p_phase = (p_phase / wsum[:, None]).astype(np.float32)
    logit_site = (p_site / wsum[:, None]).astype(np.float64)
    # numerically stable sigmoid of the blended logits
    pos = logit_site >= 0
    p_site_out = np.empty_like(logit_site)
    p_site_out[pos] = 1.0 / (1.0 + np.exp(-logit_site[pos]))
    ex = np.exp(logit_site[~pos])
    p_site_out[~pos] = ex / (1.0 + ex)
    out = ((p_state / wsum[:, None]).astype(np.float32),
           p_site_out.astype(np.float32), p_phase)
    if return_logits:
        return out + (logit_site.astype(np.float32),)
    return out


# ----------------------------------------------------------- decoder ---

def decode_with_refiner(refiner, seq: str, res: ContigResult,
                        stops=STOPS, euk: bool = True, gcode: int = 1,
                        w_ev: float = 0.25, min_cds_len: int = 90,
                        coding_threshold: float = 0.45,
                        min_intron: int = 35, max_intron=None,
                        intron_hints=(), site_threshold: float = 0.05,
                        starts=("ATG",),
                        device: str = "cpu", p_state=None, p_site=None,
                        p_phase=None):
    """Decode a contig with the neural refiner -> gene dicts.

    Same return schema as annotate._decode_genes so downstream GFF3 /
    domain / report code paths are unchanged. ``refiner`` may be None
    when precomputed ``p_state``/``p_site`` are supplied (tests,
    res.pkl replays). ``starts`` is the set of initiation codons the
    ORF scan accepts -- pass e.g. STARTS (ATG/GTG/TTG) for bacterial
    or archaeal contigs, where the model's start-site head still fires
    on annotated non-ATG starts (labels come from GFF boundaries, not
    the codon identity). The splice-rescue walk stays ATG-only.
    ``max_intron=None`` resolves the clade-conditioned cap (see
    clade_max_intron); an explicit value overrides it.
    """
    seq_u = seq.upper()
    L = len(seq_u)
    site_logits = None
    if p_state is None or p_site is None:
        p_state, p_site, p_phase2, site_logits = refiner_tracks(
            refiner, seq_u, res, w_ev, gcode, device,
            return_logits=True)
        if p_phase is None:
            p_phase = p_phase2
    if max_intron is None:
        max_intron = clade_max_intron(res)
    state_w = getattr(refiner, "state_w", None)
    spw = getattr(refiner, "site_pos_weight", None)
    p_st = _unweight_state(p_state, state_w)
    genes = []
    for strand in ("+", "-"):
        if strand == "+":
            s_seq = seq_u
            p_cds = p_st[:, ST_CDS_P] + p_st[:, ST_DUAL]
            p_int = p_st[:, ST_INT_P]
            p_int_o = p_st[:, ST_INT_M]
            p_other = p_st[:, ST_CDS_M]
            p_start, p_stop = p_site[:, S_START_P], p_site[:, S_STOP_P]
            p_don, p_acc = p_site[:, S_DON_P], p_site[:, S_ACC_P]
            if site_logits is not None:
                l_start = site_logits[:, S_START_P]
                l_stop = site_logits[:, S_STOP_P]
                l_don = site_logits[:, S_DON_P]
                l_acc = site_logits[:, S_ACC_P]
            else:
                l_start = l_stop = l_don = l_acc = None
            hints = [iv[:2] for iv in intron_hints]
            pp = p_phase[:, :3] if p_phase is not None else None
        else:
            s_seq = revcomp(seq_u)
            p_cds = p_st[::-1, ST_CDS_M] + p_st[::-1, ST_DUAL]
            p_int = p_st[::-1, ST_INT_M]
            p_int_o = p_st[::-1, ST_INT_P]
            p_other = p_st[::-1, ST_CDS_P]
            p_start = p_site[::-1, S_START_M]
            p_stop = p_site[::-1, S_STOP_M]
            p_don = p_site[::-1, S_DON_M]
            p_acc = p_site[::-1, S_ACC_M]
            if site_logits is not None:
                l_start = site_logits[::-1, S_START_M]
                l_stop = site_logits[::-1, S_STOP_M]
                l_don = site_logits[::-1, S_DON_M]
                l_acc = site_logits[::-1, S_ACC_M]
            else:
                l_start = l_stop = l_don = l_acc = None
            hints = [(L - a, L - d) for d, a in
                     (iv[:2] for iv in intron_hints)]
            pp = p_phase[::-1, 3:] if p_phase is not None else None
        genes += _viterbi_decode_strand(
            s_seq, strand, L, p_cds, p_int, p_other,
            p_start, p_stop, p_don, p_acc, pp,
            euk=euk, stops=stops, starts=starts,
            min_cds_len=min_cds_len,
            min_intron=min_intron, max_intron=max_intron,
            site_thr=site_threshold, hints=hints, p_int_other=p_int_o,
            l_start=l_start, l_stop=l_stop, l_don=l_don, l_acc=l_acc,
            **({"site_pos_weight": spw} if spw else {}))
    seen, uniq = set(), []
    for g in sorted(genes, key=lambda x: -x.get("score", 0.0)):
        key = (g["start"], g["end"], g["strand"])
        if key not in seen:
            seen.add(key)
            uniq.append(g)
    uniq = _nonoverlap_select(uniq)
    return sorted(uniq, key=lambda g: (g["start"], g["end"]))


def _unweight_state(p_state: np.ndarray,
                    state_w=None) -> np.ndarray:
    """Undo train_refiner STATE_W class-weight bias via Bayes' rule.

    ``state_w`` overrides the v2 module constant -- decode_with_refiner
    passes the checkpoint's training-time weights when present."""
    sw = np.asarray(state_w if state_w is not None else VIT_STATE_W,
                    dtype=np.float32)
    out = p_state / sw[None, :]
    return out / (out.sum(axis=1, keepdims=True) + 1e-9)


def _local_max_1d(arr: np.ndarray, rad: int) -> np.ndarray:
    out = arr.copy()
    L = len(arr)
    for k in range(1, rad + 1):
        if k >= L:
            break
        np.maximum(out[k:], arr[:-k], out=out[k:])
        np.maximum(out[:-k], arr[k:], out=out[:-k])
    return out


def _active_window(mask: np.ndarray, rad: int = 64) -> np.ndarray:
    """Exact O(L) dilation of boolean mask by +-rad bases via prefix sum."""
    L = len(mask)
    ps = np.empty(L + 1, dtype=np.int32)
    ps[0] = 0
    np.cumsum(mask.astype(np.int32), out=ps[1:])
    idx = np.arange(L)
    lo = np.maximum(0, idx - rad)
    hi = np.minimum(L, idx + rad + 1)
    return (ps[hi] - ps[lo]) > 0


def _stop_positions_by_frame(b: np.ndarray, stops) -> list[list[int]]:
    L = len(b)
    if L < 3:
        return [[], [], []]
    b0, b1, b2 = b[:-2], b[1:-1], b[2:]
    mask = np.zeros(L - 2, dtype=bool)
    for st in stops:
        sb = st.encode("ascii")
        mask |= (b0 == sb[0]) & (b1 == sb[1]) & (b2 == sb[2])
    pos = np.flatnonzero(mask)
    return [pos[(pos % 3) == g].tolist() for g in range(3)]


def _next_stop(stop_by_f: list[list[int]], c0: int, g: int) -> int:
    arr = stop_by_f[g]
    idx = bisect.bisect_left(arr, c0)
    return arr[idx] if idx < len(arr) else -1


def _rbs_track(s_seq: str, lo_spacer: int = 4, hi_spacer: int = 11,
               core: str = "AGGAGG") -> np.ndarray:
    """Per-position Shine-Dalgarno support score for start candidates.

    For every exact contiguous occurrence of the core 6-mer or its
    4/5-mer submotifs (Hyatt et al. 2010 hierarchy), credit start-codon
    positions downstream at canonical spacer [lo_spacer, hi_spacer] with
    the motif length (4/5/6). Positions keep the maximum credit across
    all hits. Vectorized: O(L) per motif per spacer offset.
    """
    L = len(s_seq)
    rbs = np.zeros(L, dtype=np.float32)
    b = np.frombuffer(s_seq.encode("ascii"), dtype=np.uint8)
    subs = ((6, ("AGGAGG",)), (5, ("AGGAG", "GGAGG")),
            (4, ("GGAG", "GAGG", "AGGA")))
    for ln, motifs in subs:
        for sub in motifs:
            n = len(sub)
            if L < n:
                continue
            sb = sub.encode("ascii")
            m = np.ones(L - n + 1, dtype=bool)
            for k in range(n):
                m &= b[k:k + len(m)] == sb[k]
            idx = np.flatnonzero(m)
            if not len(idx):
                continue
            for off in range(lo_spacer, hi_spacer + 1):
                tgt = idx + n + off
                tgt = tgt[tgt < L]
                if len(tgt):
                    np.maximum.at(rbs, tgt, float(ln))
    return rbs


def _site_ll(p: float, eps: float, log_pw: float) -> float:
    pc = p if p > eps else eps
    hi = 1.0 - eps
    if pc > hi:
        pc = hi
    return math.log(pc / (1.0 - pc)) - log_pw


def _viterbi_decode_strand(
        s_seq: str, strand: str, L: int,
        p_cds: np.ndarray, p_int: np.ndarray, p_other: np.ndarray,
        p_start: np.ndarray, p_stop: np.ndarray,
        p_don: np.ndarray, p_acc: np.ndarray,
        pp: np.ndarray | None,
        euk: bool, stops, starts,
        min_cds_len: int = 90, min_exon: int = 3,
        min_intron: int = 35, max_intron: int = 15000,
        site_thr: float = 0.05,
        peak_ratio: float = VIT_PEAK_RATIO, peak_rad: int = VIT_PEAK_RAD,
        active_thr: float = VIT_ACTIVE_THR,
        eps_state: float = VIT_EPS_STATE, eps_site: float = VIT_EPS_SITE,
        site_pos_weight: float = VIT_SITE_POS_WEIGHT,
        w_site: float = VIT_W_SITE, w_phase: float = VIT_W_PHASE,
        pen_gene: float = VIT_PEN_GENE, pen_intron: float = VIT_PEN_INTRON,
        max_prok_ov: int = VIT_MAX_PROK_OV,
        max_intron_cds_bp: int = VIT_MAX_INTRON_CDS_BP,
        int_span_cap: float = 0.0,
        w_rbs: float = 0.0,
        state_scale: float = 1.0,
        hints=(),
        p_int_other: np.ndarray | None = None,
        l_start: np.ndarray | None = None,
        l_stop: np.ndarray | None = None,
        l_don: np.ndarray | None = None,
        l_acc: np.ndarray | None = None) -> list[dict]:
    """Exact additive log-likelihood Viterbi DP over candidate sites.

    Replaces the heuristic locus/ORF/intron-chain search with a single
    global semi-Markov parse per strand over motif-validated candidate
    START/DON/ACC events. Exon and intron body scores are exact O(1)
    prefix-sum queries against non-gene background; site transitions use
    the Bayes-calibrated Bernoulli log-likelihood ratio
    ``logit(p_site) - log(site_pos_weight)``.

    ``int_span_cap`` (0 = disabled): floor on the accumulated intron-body
    score ``P_int[a] - P_int[d]`` of a single intron. Without it the cost
    of a long intron grows linearly with length even when the interior
    is genuinely intronic-but-weakly-so, making multi-kb introns more
    expensive than splitting the gene (pen_gene) -- the dominant rice
    failure mode (int_sc_neg). A cap of e.g. -20 keeps long introns
    affordable while preserving the per-base penalty for short ones.
    """
    b = np.frombuffer(s_seq.encode("ascii"), dtype=np.uint8)
    stop_by_f = _stop_positions_by_frame(b, stops)

    pc = np.clip(p_cds, eps_state, 1.0)
    if euk:
        pi = np.clip(p_int, eps_state, 1.0)
        pbg = np.clip(1.0 - p_cds - p_int, eps_state, 1.0)
    else:
        pi = None
        pbg = np.clip(1.0 - p_cds, eps_state, 1.0)
    ll_bg = np.log(pbg)
    ll_cds = np.log(pc) - ll_bg
    if state_scale != 1.0:
        # adjacent-base state probs are strongly correlated, so the
        # exact Markov-parse sum overweights long spans; scaling the
        # per-base log-likelihoods down is the standard shrinkage
        # correction (plan sec 4.2.2)
        ll_cds = ll_cds * state_scale
    # B16: intron log-likelihood uses a background that excludes
    # opposite-strand CDS/intron mass, so introns overlapping a nested
    # antisense gene (or its introns) score ~0 (neutral) instead of
    # strongly negative -- the dominant cause of false host-gene
    # splits. Since state columns sum to 1:
    #   intergenic + rna + cds_same = 1 - int_same - cds_opp - int_opp
    if euk:
        io = p_int_other if p_int_other is not None else 0.0
        pbg_int = np.clip(1.0 - p_int - p_other - io, eps_state, 1.0)
    else:
        pbg_int = None

    P_cds = np.empty(L + 1, dtype=np.float64)
    P_cds[0] = 0.0
    np.cumsum(ll_cds, out=P_cds[1:])

    if pp is not None and w_phase > 0.0:
        pp3 = pp / (pp.sum(axis=1, keepdims=True) + 1e-9)
        ll_ph = np.log(np.clip(pp3, 0.01, 1.0)) - math.log(1.0 / 3.0)
        idx = np.arange(L)
        P_ex = []
        for g in range(3):
            ph_g = (idx - g) % 3
            ps = np.empty(L + 1, dtype=np.float64)
            ps[0] = 0.0
            np.cumsum(ll_cds + w_phase * ll_ph[idx, ph_g], out=ps[1:])
            P_ex.append(ps)
    else:
        P_ex = [P_cds, P_cds, P_cds]

    if euk:
        ll_int = np.log(pi) - np.log(pbg_int)
        if state_scale != 1.0:
            ll_int = ll_int * state_scale
        P_int = np.empty(L + 1, dtype=np.float64)
        P_int[0] = 0.0
        np.cumsum(ll_int, out=P_int[1:])
        strong_cds = ((p_cds >= 0.70) & (p_int < 0.20)).astype(np.int32)
        P_scds = np.empty(L + 1, dtype=np.int32)
        P_scds[0] = 0
        np.cumsum(strong_cds, out=P_scds[1:])
    else:
        P_int = None
        P_scds = None

    # Active-region mask suppresses unsupervised intergenic site noise
    # (train_refiner masks L_site to +-500 bp around annotated genes).
    if active_thr > 0.0:
        act_sig = (p_cds + p_int) if euk else p_cds
        act_mask = _active_window(act_sig >= active_thr, 64)
    else:
        act_mask = None

    starts_set = set(starts)
    smask = p_start >= site_thr
    if act_mask is not None:
        smask &= act_mask
    if peak_ratio > 0.0:
        smask &= p_start >= peak_ratio * _local_max_1d(p_start, peak_rad)
    cand_starts = [int(i) for i in np.flatnonzero(smask)
                   if i + 3 <= L and s_seq[i:i + 3] in starts_set]

    hint_set = set(hints)
    hint_d = {d for d, _ in hint_set}
    hint_a = {a for _, a in hint_set}

    if euk:
        dmask = p_don >= site_thr
        if act_mask is not None:
            dmask &= act_mask
        if peak_ratio > 0.0:
            dmask &= p_don >= peak_ratio * _local_max_1d(p_don, peak_rad)
        don_raw = set(int(d) for d in np.flatnonzero(dmask)
                      if 3 <= d <= L - min_intron - 3) | hint_d
        cand_dons = sorted(d for d in don_raw
                           if 3 <= d <= L - min_intron - 3
                           and s_seq[d:d + 2] in ("GT", "GC", "AT"))
        don_motif = {d: s_seq[d:d + 2] for d in cand_dons}

        amask = p_acc >= site_thr
        if act_mask is not None:
            amask &= act_mask
        if peak_ratio > 0.0:
            amask &= p_acc >= peak_ratio * _local_max_1d(p_acc, peak_rad)
        acc_raw = set(int(x) + 1 for x in np.flatnonzero(amask)
                      if min_intron + 2 <= x + 1 <= L - 3) | hint_a
        cand_accs = sorted(a for a in acc_raw
                           if min_intron + 2 <= a <= L - 3
                           and s_seq[a - 2:a] in ("AG", "AC"))
        acc_motif = {a: s_seq[a - 2:a] for a in cand_accs}
    else:
        cand_dons, cand_accs = [], []
        don_motif, acc_motif = {}, {}

    events = ([(a, 0) for a in cand_accs]
              + [(s, 1) for s in cand_starts]
              + [(d, 2) for d in cand_dons])
    events.sort()

    best_bg_score = 0.0
    best_bg_gid = -1
    genes_pool = []
    don_dp = {}
    acc_dp = {}
    best_at_stop = {}
    stop_heap = []
    in_heap = set()
    ov_limit = 0 if euk else max_prok_ov

    def _record_stop(u, sc, term_key, start_pos):
        prev = best_at_stop.get(u)
        if prev is None or sc > prev[0]:
            best_at_stop[u] = (sc, term_key, start_pos)
            if u not in in_heap:
                in_heap.add(u)
                heapq.heappush(stop_heap, (u + 3, u))

    def _flush_bg(pos):
        nonlocal best_bg_score, best_bg_gid
        while stop_heap and stop_heap[0][0] <= pos:
            end, u = heapq.heappop(stop_heap)
            sc, tkey, spos = best_at_stop[u]
            gid = len(genes_pool)
            genes_pool.append((end, sc, tkey, u, spos))
            if sc > best_bg_score:
                best_bg_score = sc
                best_bg_gid = gid

    log_pw = math.log(site_pos_weight) if site_pos_weight > 0 else 0.0
    n_dons = len(cand_dons)

    def sll(prob_arr, logit_arr, i):
        # raw logits bypass the eps_site clip that collapses every
        # confident site to one value (B9); probabilities fall back
        # to the legacy clipped path for precomputed-p_site callers
        if logit_arr is not None:
            return float(logit_arr[i]) - log_pw
        return _site_ll(float(prob_arr[i]), eps_site, log_pw)

    # Prokaryotic RBS evidence (Shine-Dalgarno). The audit on held-out
    # prokaryotes (scripts/audit_prok_starts.py) showed annotated starts
    # carry strongly enriched SD motifs vs both internal decoys and the
    # decoder's wrongly-chosen starts, while Mycoplasma (leaderless/SD-
    # poor biology) shows almost none -- so the weight is scaled per
    # contig by the canonical-SD enrichment of candidate starts over
    # background interior motif positions, not applied as a fixed bonus.
    rbs = None
    rbs_w = 0.0
    if w_rbs > 0.0 and not euk and cand_starts:
        rbs = _rbs_track(s_seq)
        canon = rbs >= 4.0
        fg = float(canon[np.asarray(cand_starts)].mean())
        # background: start-motif positions inside strongly-coding
        # sequence that were not selected as candidates (dominated by
        # interior in-frame motifs, not real starts)
        if len(starts_set):
            mmask = np.zeros(L - 2, dtype=bool)
            b = np.frombuffer(s_seq.encode("ascii"), dtype=np.uint8)
            for st_motif in starts_set:
                sb = st_motif.encode("ascii")
                mmask |= ((b[:-2] == sb[0]) & (b[1:-1] == sb[1])
                          & (b[2:] == sb[2]))
            ipos = np.flatnonzero(mmask)
            ipos = ipos[(p_cds[ipos] >= 0.7)]
            if len(ipos):
                is_cand = np.zeros(L, dtype=bool)
                is_cand[np.asarray(cand_starts)] = True
                ipos = ipos[~is_cand[ipos]]
            bg = float(canon[ipos].mean()) if len(ipos) else 0.0
        else:
            bg = 0.0
        # bsub diff .62 / t7 .89 -> mult ~1.0; mjan .14 -> .28;
        # myco .07 -> .14 (SD-poor genomes get almost no RBS weight)
        mult = min(1.0, max(0.0, (fg - bg) * 2.0))
        rbs_w = w_rbs * mult

    for pos, kind in events:
        if kind == 1:  # START
            s = pos
            _flush_bg(s)
            prev_sc = best_bg_score
            prev_gid = best_bg_gid
            # Prokaryotic short operon overlap (e.g. 1-bp TAATG, 4-bp ATGA)
            if ov_limit > 0 and stop_heap:
                for end_p, u_p in stop_heap:
                    if s < end_p <= s + ov_limit:
                        sc_p, tkey_p, spos_p = best_at_stop[u_p]
                        ov = end_p - s
                        adj = sc_p - float(P_cds[end_p] - P_cds[s]) - 0.5 * ov
                        if adj > prev_sc:
                            gid_p = len(genes_pool)
                            genes_pool.append((end_p, sc_p, tkey_p, u_p, spos_p))
                            prev_sc = adj
                            prev_gid = gid_p

            s_sc = prev_sc + pen_gene + w_site * sll(
                p_start, l_start, s)
            if rbs is not None and rbs_w > 0.0:
                s_sc += rbs_w * (float(rbs[s]) / 6.0)
            g = s % 3
            u = _next_stop(stop_by_f, s + 3, g)
            skey = ("START", s, prev_gid)
            if u >= 0 and u + 3 - s >= min_cds_len:
                ex_sc = float(P_ex[g][u + 3] - P_ex[g][s])
                tot = s_sc + ex_sc + w_site * sll(
                    p_stop, l_stop, u)
                if tot > prev_sc:
                    _record_stop(u, tot, skey, s)
            if euk and n_dons:
                d_lo = bisect.bisect_left(cand_dons, s + min_exon)
                d_hi = bisect.bisect_right(cand_dons, u + 2 if u >= 0 else L)
                for di in range(d_lo, d_hi):
                    d = cand_dons[di]
                    ex_sc = float(P_ex[g][d] - P_ex[g][s])
                    sc = (s_sc + ex_sc + pen_intron
                          + w_site * sll(p_don, l_don, d))
                    dk = (d, (d - g) % 3)
                    cur = don_dp.get(dk)
                    if cur is None or sc > cur[0]:
                        don_dp[dk] = (sc, skey, d - s, s)

        elif kind == 2:  # DON
            d = pos
            dm = don_motif[d]
            is_u12 = (dm == "AT")
            motif_prior = 0.0 if dm == "GT" else (-0.5 if dm == "GC" else -3.0)
            a_lo = bisect.bisect_left(cand_accs, d + min_intron)
            a_hi = bisect.bisect_right(cand_accs, min(L - 3, d + max_intron))
            if a_lo >= a_hi:
                continue
            active = [(ph, don_dp[(d, ph)]) for ph in (0, 1, 2)
                      if (d, ph) in don_dp]
            if not active:
                continue
            dkeys = [(ph, e[0], ("DON", d, ph, e[1]), e[2], e[3])
                     for ph, e in active]
            scds_d = int(P_scds[d])
            p_int_d = float(P_int[d])
            for ai in range(a_lo, a_hi):
                a = cand_accs[ai]
                if (max_intron_cds_bp > 0
                        and int(P_scds[a]) - scds_d > max_intron_cds_bp):
                    break
                if is_u12 != (acc_motif[a] == "AC"):
                    continue
                int_span = float(P_int[a]) - p_int_d
                if int_span_cap < 0.0:
                    int_span = max(int_span, int_span_cap)
                edge_base = (int_span + motif_prior
                             + w_site * sll(p_acc, l_acc, a - 1)
                             + (2.0 if (d, a) in hint_set else 0.0))
                for ph, d_sc, dkey, cds_len_so_far, spos in dkeys:
                    if ph == 1 and (s_seq[d - 1] + s_seq[a:a + 2]) in stops:
                        continue
                    if ph == 2 and (s_seq[d - 2:d] + s_seq[a]) in stops:
                        continue
                    sc = d_sc + edge_base
                    ak = (a, ph)
                    cur = acc_dp.get(ak)
                    if cur is None or sc > cur[0]:
                        acc_dp[ak] = (sc, dkey, cds_len_so_far, spos)

        else:  # ACC (kind == 0)
            a = pos
            for ph in (0, 1, 2):
                entry = acc_dp.get((a, ph))
                if entry is None:
                    continue
                a_sc, a_prev, cds_len_so_far, spos = entry
                akey = ("ACC", a, ph, a_prev)
                g = (a - ph) % 3
                c0 = a + ((3 - ph) % 3)
                u = _next_stop(stop_by_f, c0, g)
                if u >= 0 and cds_len_so_far + (u + 3 - a) >= min_cds_len:
                    ex_sc = float(P_ex[g][u + 3] - P_ex[g][a])
                    tot = a_sc + ex_sc + w_site * sll(
                        p_stop, l_stop, u)
                    _record_stop(u, tot, akey, spos)
                d_lo = bisect.bisect_left(cand_dons, a + min_exon)
                d_hi = bisect.bisect_right(cand_dons, u + 2 if u >= 0 else L)
                for di in range(d_lo, d_hi):
                    d = cand_dons[di]
                    ex_sc = float(P_ex[g][d] - P_ex[g][a])
                    sc = (a_sc + ex_sc + pen_intron
                          + w_site * sll(p_don, l_don, d))
                    dk = (d, (d - g) % 3)
                    cur = don_dp.get(dk)
                    if cur is None or sc > cur[0]:
                        don_dp[dk] = (sc, akey, cds_len_so_far + (d - a), spos)

    _flush_bg(L + 1)

    genes = []
    gid = best_bg_gid
    while gid >= 0:
        end, sc, tkey, u, spos = genes_pool[gid]
        ivs = []
        node = tkey
        prev_gid = -1
        while True:
            if node[0] == "START":
                a_pos, prev_gid = node[1], node[2]
                break
            elif node[0] == "ACC":
                acc_pos, _ph, dnode = node[1], node[2], node[3]
                don_pos, _dph, prev_node = dnode[1], dnode[2], dnode[3]
                ivs.append((don_pos, acc_pos))
                node = prev_node
            else:
                raise RuntimeError(f"unexpected traceback node {node[0]}")
        ivs.reverse()
        prev_sc = genes_pool[prev_gid][1] if prev_gid >= 0 else 0.0
        g_score = sc - prev_sc
        ex_slices = []
        cur_e = a_pos
        for d, ac in ivs:
            ex_slices.append((cur_e, d))
            cur_e = ac
        ex_slices.append((cur_e, end))
        tot_c = sum(float(p_cds[s0:e0].sum()) for s0, e0 in ex_slices)
        tot_o = sum(float(p_other[s0:e0].sum()) for s0, e0 in ex_slices)
        share = tot_c / (tot_c + tot_o + 1e-9)
        if share >= 0.25 and g_score > 0:
            g_dict = {"strand": strand, "frame": None, "domains": [],
                      "score": g_score, "strand_share": share}
            if strand == "+":
                g_dict["start"], g_dict["end"], g_dict["introns"] = (
                    a_pos, end, ivs)
            else:
                g_dict["start"], g_dict["end"] = L - end, L - a_pos
                g_dict["introns"] = [(L - ac, L - d)
                                     for d, ac in reversed(ivs)]
            genes.append(g_dict)
        gid = prev_gid
    genes.reverse()
    return genes


def _refiner_decode_strand(seq_u, L, p_state, p_site, res, strand,
                           euk, stops, min_cds_len, coding_threshold,
                           min_intron, max_intron, intron_hints,
                           site_threshold, starts=("ATG",),
                           p_phase=None):
    """One strand, all in the strand's reading direction.

    For '-' the sequence is revcomp'd and every posterior row is
    reversed, so loci/introns/ORFs are scanned forward; results are
    mapped back to genomic coords at emit time.
    """
    if strand == "+":
        s_seq = seq_u
        # ST_DUAL bases are CDS on BOTH strands (train_refiner assigns
        # overlapping opposite-strand CDS exclusively to ST_DUAL) --
        # dropping them zeroes p_cds exactly where real antisense
        # overlap exists. p_other stays single-strand so the strand
        # share term still discriminates shadow ORFs.
        p_cds = p_state[:, ST_CDS_P] + p_state[:, ST_DUAL]
        p_int = p_state[:, ST_INT_P]
        p_other = p_state[:, ST_CDS_M]
        p_start, p_stop = p_site[:, S_START_P], p_site[:, S_STOP_P]
        p_don, p_acc = p_site[:, S_DON_P], p_site[:, S_ACC_P]
        hints = [iv[:2] for iv in intron_hints]
        pp = p_phase[:, :3] if p_phase is not None else None
    else:
        s_seq = revcomp(seq_u)
        p_cds = p_state[::-1, ST_CDS_M] + p_state[::-1, ST_DUAL]
        p_int = p_state[::-1, ST_INT_M]
        p_other = p_state[::-1, ST_CDS_P]
        p_start = p_site[::-1, S_START_M]
        p_stop = p_site[::-1, S_STOP_M]
        p_don = p_site[::-1, S_DON_M]
        p_acc = p_site[::-1, S_ACC_M]
        hints = [(L - a, L - d) for d, a in
                 (iv[:2] for iv in intron_hints)]
        pp = p_phase[::-1, 3:] if p_phase is not None else None
    p_bg = 1.0 - p_cds
    # bridge adjacent loci across intron-deep valleys: a long intron
    # whose posterior decays mid-span splits one gene into two loci,
    # and the (d, a) candidate spanning the gap is then never proposed
    loci = _refiner_loci(p_cds, p_int, coding_threshold, L,
                         bridge=max_intron)
    iprior = _intron_prior(res)
    out = []
    for lo, hi in loci:
        out += _refiner_decode_locus(
            s_seq, lo, hi, strand, L, res, euk, stops, min_cds_len,
            coding_threshold, min_intron, max_intron, hints,
            site_threshold, starts, p_cds, p_int, p_other, p_bg,
            p_start, p_stop, p_don, p_acc, iprior, pp)
    return out


def _refiner_loci(p_cds, p_int, coding_threshold, L, pad=300,
                  bridge=0):
    """Active gene loci: contiguous regions where the 100 bp-smoothed
    exon+intron posterior reaches 0.20 and the run's max CDS posterior
    passes coding_threshold. Padded +-300 bp and merged. Loci closer
    than ``bridge`` are additionally merged when the gap carries
    intron-posterior mass -- long-intron bridging (a weak mid-intron
    valley must not split one gene into two loci)."""
    sig = np.convolve(p_cds + p_int, np.ones(100) / 100.0, mode="same")
    mask = sig >= 0.20
    loci, i = [], 0
    while i < L:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < L and mask[j + 1]:
            j += 1
        if p_cds[i:j + 1].max() >= coding_threshold:
            loci.append((max(0, i - pad), min(L, j + 1 + pad)))
        i = j + 1
    merged = []
    for lo, hi in loci:
        if merged and (lo <= merged[-1][1] or
                       (bridge and lo - merged[-1][1] <= bridge
                        and p_int[merged[-1][1]:lo].mean()
                        >= DEC_BRIDGE_PINT)):
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return [iv for iv in merged if iv[1] - iv[0] > 100]


def _refiner_intron_candidates(s_seq, lo, hi, min_intron, max_intron,
                               p_don, p_acc, p_int, p_cds, hints,
                               site_threshold):
    """Scored motif-validated intron candidates inside [lo, hi), as
    (ll, d, acc) sorted by ll desc.

    Candidates are anchored on contiguous intronic runs of the state
    posterior ((p_int >= 0.15) & (p_int >= 0.35 * p_cds), len >=
    min_intron - 20, peak p_int >= 0.25) plus split-alignment hints,
    rather than pairing every motif-valid donor with every acceptor
    within max_intron: saturated site posteriors otherwise let shifted
    GT..AG decoys inside the same intron outscore the true boundary
    pair on interior intron mass and flood the locus-wide candidate
    budget. Each run keeps at most its 6 best (d, a) pairs so one
    noisy intron never crowds out other introns of the same locus.

    The pair score adds a 4-bp CDS<->intron contrast step at each
    boundary: a true donor sits at a falling CDS / rising intron edge
    (and mirror-image at the acceptor), so the step breaks the
    site-logit plateau tie in favor of the exact state transition."""
    hint_xy = list(hints)
    mask = (p_int[lo:hi] >= DEC_RUN_PINT) & (p_int[lo:hi] >=
                                           DEC_RUN_RATIO
                                           * p_cds[lo:hi])
    raw = []
    i, n = 0, hi - lo
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        if (j + 1 - i >= min_intron - 20
                and p_int[lo + i:lo + j + 1].max() >= DEC_RUN_PEAK):
            raw.append((lo + i, lo + j + 1))
        i = j + 1
    # merge runs separated by less than DEC_MIN_EXON: a dip shorter
    # than the shortest legal exon (9 bp micro-exon) cannot separate
    # two introns (the state posterior often dips for a few bp inside
    # one intron). A merged run may span several true introns --
    # interior donors/acceptors are searched and the chain DP
    # arbitrates which non-overlapping subset to excise.
    runs = []
    for i0, i1 in raw:
        if runs and i0 - runs[-1][1] < DEC_MIN_EXON:
            runs[-1] = (runs[-1][0], i1, runs[-1][2])
        else:
            runs.append((i0, i1, 20))
    for hd, ha in hint_xy:
        if lo < hd < ha < hi:
            runs.append((hd, ha, 12))
    if not runs:
        # fallback: no intronic run detected but splice sites may
        # still exist (very short or weak introns) -- scan local
        # site maxima instead of anchoring on state runs
        runs = []
        for x in range(lo + min_intron, hi - min_intron):
            if (p_don[x] >= site_threshold
                    and p_don[x] >= p_don[x - 1]
                    and p_don[x] >= p_don[x + 1]):
                runs.append((x, x + min_intron + DEC_FALLBACK_LEN,
                             15))

    cands = {}
    for i0, i1, rad in runs:
        # donors: anywhere from rad before the run to min_intron
        # before its end (the run may bleed into the flanking exon or
        # cover several introns, so the true boundary need not sit at
        # the run edge); acceptors mirror-symmetric
        d_lo = max(lo + 3, i0 - rad)
        d_hi = min(hi - min_intron, i1 - min_intron + 1)
        a_lo = max(lo + min_intron + 2, i0 + min_intron)
        a_hi = min(hi, i1 + rad)
        # U2 (GT..AG, GC..AG) and U12 (AT..AC) splice classes; the
        # AT..AC pair is validated jointly below so a lone AT donor or
        # AC acceptor cannot form a candidate
        dons = [(d, s_seq[d:d + 2]) for d in range(d_lo, d_hi)
                if s_seq[d:d + 2] in ("GT", "GC", "AT")
                and (p_don[d] >= site_threshold
                     or any(abs(d - hd) <= 6 for hd, _ in hint_xy))]
        accs = [(a, s_seq[a - 2:a]) for a in range(a_lo, a_hi)
                if s_seq[a - 2:a] in ("AG", "AC")
                and (p_acc[a - 1] >= site_threshold
                     or any(abs(a - ha) <= 6 for _, ha in hint_xy))]
        local_pairs = []
        for d, dm in dons:
            # 4-bp CDS->intron state contrast across the donor edge
            step_d = float(p_cds[max(lo, d - 4):d].mean()
                           - p_int[max(lo, d - 4):d].mean()
                           + p_int[d:min(hi, d + 4)].mean()
                           - p_cds[d:min(hi, d + 4)].mean())
            for a, am in accs:
                if not (min_intron <= a - d <= max_intron):
                    continue
                # splice-class consistency: U2 donors need AG, the
                # U12 AT donor needs AC
                if (dm == "AT") != (am == "AC"):
                    continue
                # 4-bp intron->CDS state contrast across the acceptor
                step_a = float(p_int[max(lo, a - 4):a].mean()
                               - p_cds[max(lo, a - 4):a].mean()
                               + p_cds[a:min(hi, a + 4)].mean()
                               - p_int[a:min(hi, a + 4)].mean())
                ll = (math.log(max(float(p_don[d]), 1e-6))
                      + math.log(max(float(p_acc[a - 1]), 1e-6))
                      + float(np.log(np.clip(p_int[d:a], 1e-6, 1)).mean())
                      - float(np.log(np.clip(p_cds[d:a], 1e-6, 1)).mean())
                      + 1.5 * (step_d + step_a)
                      + (0.3 if dm == "GT" else 0.0))
                if any(abs(d - hd) <= 6 and abs(a - ha) <= 6
                       for hd, ha in hint_xy):
                    ll += 2.0
                if ll > DEC_PAIR_LL:
                    local_pairs.append((ll, d, a))
        # keep the 8 best pairs per run: one intron can never starve
        # the locus-wide candidate budget, but a merged run covering
        # two adjacent introns still emits both true pairs
        for ll, d, a in sorted(local_pairs, key=lambda x: -x[0])[:8]:
            if (d, a) not in cands or ll > cands[(d, a)]:
                cands[(d, a)] = ll
    return sorted(((ll, d, a) for (d, a), ll in cands.items()),
                  key=lambda x: -x[0])


def _refiner_intron_chains(cands, iprior, s_seq=None, lo=0, hi=0,
                           stops=STOPS, K=12):
    """Top-K non-overlapping intron subsets for ORF scanning.

    Each candidate's edge score is discounted by the taxon-conditioned
    intron-length prior; mutually overlapping candidates are then
    bucketed so a chain keeps at most one member per bucket. All
    candidates compete in the bucket DP -- no global top-N truncation
    before bucketing (one intron with many shifted decoys must not
    crowd out the downstream introns of a multi-exon gene) -- and each
    bucket contributes its top-3 alternatives. The empty chain and
    every singleton are always returned so unspliced and single-intron
    scans always reach arbitration.

    When s_seq/lo/hi/stops are given, a per-ATG beam stop-rescue walk
    additionally emits chains for genes the keep/skip DP cannot
    assemble: when an in-frame stop codon falls inside an un-excised
    candidate's span, the walk branches over that bucket's top
    candidates, preserving codon phase across each junction, so
    transcripts with 4+ introns (or one mis-framed decoy) still emit
    their complete excision set."""
    mu, sigma, alpha = iprior
    cands_p = sorted(((ll - alpha * abs((a - d) - mu) / sigma, d, a)
                      for ll, d, a in cands), key=lambda x: (x[1], x[2]))
    if not cands_p:
        return [[]]
    # weighted interval scheduling beam: candidates are processed in
    # donor order and a chain may take one only when its donor clears
    # the chain's max acceptor. No bucketing: a candidate that spans
    # two true adjacent introns (state posterior bleeding over the
    # internal exon) can coexist in the beam while the non-overlapping
    # true pair still forms its own higher-scoring chain. Skipping is
    # implicit -- states persist without taking a candidate.
    beam = [(0.0, (), -1)]
    for ll, d, a in cands_p:
        beam += [(s + ll, st + ((d, a),), max(ma, a))
                 for s, st, ma in beam if d >= ma]
        beam.sort(key=lambda x: -x[0])
        seen = set()
        beam = [x for x in beam if not (x[1] in seen or seen.add(x[1]))]
        beam = beam[:K]
    chains = [list(st) for _s, st, _ma in beam]
    have = {tuple(st) for st in chains}
    if () not in have:
        have.add(())
        chains.append([])
    for _ll, d, a in cands_p:
        if ((d, a),) not in have:
            have.add(((d, a),))
            chains.append([(d, a)])
    if s_seq is not None and hi > lo:
        for ch in _rescue_chains(s_seq, lo, hi, cands_p, stops, have):
            chains.append(ch)
    return chains


def _rescue_chains(s_seq, lo, hi, cands_p, stops, have):
    """Per-ATG stop-rescue splice walks over the intron candidates.

    For each in-locus ATG, walk codons in transcript order. An
    in-frame stop overlapping an un-excised candidate's span cannot be
    a real transcript stop -- branch over the top-3 such candidates,
    splicing out each (d, a) that preserves phase (the junction codon
    formed across the splice must not itself be a stop). A stop with
    no overlapping candidate is a genuine terminal codon and yields
    the accumulated excision set as a candidate chain. Beam width 4
    caps combinatorial blow-up on decoy-rich loci."""
    n = hi - lo
    out = []
    # cands_p is (ll, d, a) sorted by (d, a); rescue hits must rank by
    # SCORE, not coordinate -- sorted-by-d hit[:3] picks the three
    # leftmost decoy donors over a higher-scoring true donor.
    cands_d = [c[1] for c in cands_p]
    max_d = cands_d[-1] if cands_d else -1
    for t0 in range(0, n - 2):
        if lo + t0 >= max_d:
            break  # no excisable candidate can start downstream
        if s_seq[lo + t0:lo + t0 + 3] != "ATG":
            continue
        # Transcript coords between excisions are contiguous, so tx is
        # run-length encoded as a list of half-open (start, end) ranges
        # plus its decoded length. A flat per-base list made each step
        # an O(len) copy -> O(n^2) per walk, which dominated runtime on
        # long ORFs; appends below are amortized O(1).
        beam = [(t0, [(lo + t0, lo + t0 + 1)], 1, ())]
        for _step in range(n):
            new_beam = []
            for p, runs, tlen, exc in beam:
                nxt = p + 1
                if nxt >= n:
                    continue
                c = lo + nxt
                if runs[-1][1] == c:
                    runs[-1] = (runs[-1][0], c + 1)
                else:
                    runs.append((c, c + 1))  # post-excision jump
                tlen += 1
                if tlen % 3 != 0:
                    new_beam.append((nxt, runs, tlen, exc))
                    continue
                # last 3 transcript coords (codon just completed),
                # collected back-to-front across run boundaries
                tail = []
                for rs_, re_ in reversed(runs):
                    k = min(3 - len(tail), re_ - rs_)
                    tail.extend(range(re_ - 1, re_ - 1 - k, -1))
                    if len(tail) == 3:
                        break
                cod = s_seq[tail[2]] + s_seq[tail[1]] + s_seq[tail[0]]
                if cod not in stops:
                    new_beam.append((nxt, runs, tlen, exc))
                    continue
                # candidates spanning this stop codon that are still
                # free (not excised and not overlapping an excision);
                # donors are sorted so only the d <= tail[0] prefix is
                # inspected, and the slice is ranked by score
                hit = sorted((cand for cand
                              in cands_p[:bisect_right(cands_d, tail[0])]
                              if tail[2] < cand[2]
                              and not any(cand[1] < ea and cand[2] > ed
                                          for ed, ea in exc)),
                             key=lambda x: -x[0])
                if not hit:
                    if exc and exc not in have:
                        have.add(exc)
                        out.append(list(exc))
                    continue
                for _, d, a in hit[:3]:
                    if d <= runs[0][0] or d <= (exc[-1][1]
                                                if exc else -1):
                        continue
                    # tx_trim = coords < d, still run-encoded
                    trim, tlen_t = [], 0
                    for rs_, re_ in runs:
                        if rs_ >= d:
                            break
                        re_c = min(re_, d)
                        trim.append((rs_, re_c))
                        tlen_t += re_c - rs_
                    if not tlen_t:
                        continue
                    rem = tlen_t % 3
                    if rem and a + (3 - rem) <= hi:
                        jc = []
                        for rs_, re_ in reversed(trim):
                            k = min(rem - len(jc), re_ - rs_)
                            jc.extend(range(re_ - 1, re_ - 1 - k, -1))
                            if len(jc) == rem:
                                break
                        jcod = ("".join(s_seq[x] for x in reversed(jc))
                                + s_seq[a:a + (3 - rem)])
                        if jcod in stops:
                            continue
                    new_beam.append((a - lo - 1, trim, tlen_t,
                                     exc + ((d, a),)))
            if not new_beam:
                break
            # dedupe identical (position, excision-set) states that
            # branch convergence produces, before the width-4 cap
            seen_st = set()
            beam = []
            for st in new_beam:
                key = (st[0], st[3])
                if key in seen_st:
                    continue
                seen_st.add(key)
                beam.append(st)
                if len(beam) == 4:
                    break
    return out


def _refiner_orfs(seq_s, pos, lo, hi, chain, strand, L, res, stops,
                  min_cds_len, s_seq, p_cds, p_int, p_other, p_bg,
                  p_start, p_stop, hint_xy, intron_ll,
                  starts=("ATG",), pp=None):
    """ATG->stop ORFs on the (possibly spliced) forward transcript.

    ``pos`` maps transcript index -> strand-local genomic coord
    (revcomp space on '-'). Exon-chain phase and junction codons are
    implicit: a wrong intron yields an in-frame stop and the ORF
    truncates. Scores come from refiner state/site posteriors plus the
    Stage-1 frame-consistency term (each exon's implied global frame
    via annotate._exon_frames, so a mis-phased join loses support)."""
    n = len(seq_s)
    by_stop = {}
    # next in-frame stop codon per start position, O(n) backwards per
    # reading frame. The scan advances t by 1 across ALL three frames,
    # so a start with no downstream stop must skip (continue), never
    # break -- the old `break` aborted the whole locus the first time
    # any frame ran out of stops, silently dropping every later gene.
    next_stop = [-1] * n
    for f in range(3):
        last = -1
        # largest codon start <= n - 3 with index % 3 == f
        end_i = n - 3 - ((n - 3 - f) % 3)
        for i in range(end_i, -1, -3):
            if seq_s[i:i + 3] in stops:
                last = i
            next_stop[i] = last
    for t in range(n - 2):
        if seq_s[t:t + 3] not in starts:
            continue
        u = next_stop[t + 3] if t + 3 <= n - 3 else -1
        if u < 0:
            continue
        a_t, b_t = t, u + 3            # CDS occupies [a_t, b_t) tx
        a, bnd = pos[a_t], pos[b_t - 1] + 1
        if b_t - a_t < min_cds_len or a >= hi or bnd <= lo:
            continue
        ivs = [iv for iv in chain if a < iv[0] and iv[1] <= bnd]
        tex = np.array(pos[a_t:b_t])
        # exon purity gate: an ORF whose exons read through predicted
        # intron/intergenic mass is a readthrough artifact -- require
        # mean CDS support over exons and per-exon support >= 0.35
        if float(p_cds[tex].mean()) < 0.50:
            continue
        cur_e = a
        pure = True
        for d, ac in ivs:
            if d > cur_e and float(p_cds[cur_e:d].mean()) < 0.35:
                pure = False
                break
            cur_e = ac
        if pure and (bnd > cur_e
                     and float(p_cds[cur_e:bnd].mean()) < 0.35):
            pure = False
        if not pure:
            continue
        cds_ll = float((np.log(np.clip(p_cds[tex], 1e-6, 1))
                        - np.log(np.clip(p_bg[tex], 1e-6, 1))).mean())
        share = float((p_cds[tex]
                       / (p_cds[tex] + p_other[tex] + 1e-9)).mean())
        if share < 0.25:
            continue
        g = {"strand": strand, "introns": [], "frame": None,
             "domains": []}
        if strand == "+":
            g["start"], g["end"], g["introns"] = a, bnd, ivs
        else:
            g["start"], g["end"] = L - bnd, L - a
            g["introns"] = [(L - acc, L - d) for d, acc in ivs]
        n_hint = sum(1 for d, acc in ivs
                     if any(abs(d - hd) <= 12 and abs(acc - ha) <= 12
                            for hd, ha in hint_xy))
        if res.p_frame[:, :6].sum() > 0:
            exf = _exon_frames(g, res)
            n_fb = sum(b1 - b0 for _g, b0, b1 in exf)
            frame_sup = (sum(float(res.p_frame[b0:b1, gx].sum())
                             for gx, b0, b1 in exf)
                         / max(n_fb, 1)) if n_fb else 0.0
        else:
            frame_sup = 0.0
        cds_len = b_t - a_t
        # codon-phase support (v2 head): tx position t has expected
        # phase (t - a_t) % 3; a mis-phased exon join drops the mean
        phase_sup = 0.0
        if pp is not None:
            phase_sup = float(
                pp[tex, np.arange(b_t - a_t) % 3].mean())
        # boundary contrast steps: a true start sits at the rising CDS
        # edge, a true stop at the falling edge -- this discriminates
        # the exact boundary ATG/stop from shifted in-frame alternates
        step_start = float(p_cds[a:min(L, a + 12)].mean()
                           - p_cds[max(0, a - 12):a].mean())
        step_stop = float(p_cds[max(0, bnd - 12):bnd].mean()
                          - p_cds[bnd:min(L, bnd + 12)].mean())
        g["body"] = max(0.0, cds_ll + frame_sup + 0.5 * phase_sup)
        g["n_hint_introns"] = n_hint
        g["strand_share"] = share
        # when the v2 phase head is available its base-exact posterior
        # dominates the coarse 50-bp Stage-1 frame vote (DEC_W_FRAME
        # keeps a small prior so phase-flat regions still see it)
        eff_frame = (DEC_W_FRAME * frame_sup + phase_sup
                     if pp is not None else frame_sup)
        g["score"] = ((cds_ll + eff_frame) * math.log1p(cds_len)
                      + math.log(max(float(p_start[a]), 1e-6))
                      + math.log(max(float(p_stop[pos[b_t - 3]]), 1e-6))
                      + 2.0 * (step_start + step_stop)
                      + sum(intron_ll.get(iv, 0.0) for iv in ivs)
                      + 0.4 * n_hint)
        if g["score"] <= 0:
            continue
        # collapse alternative starts sharing a stop + intron chain:
        # the better-supported start wins the locus, not a flood of
        # near-identical calls competing in nonoverlap arbitration
        key = (bnd, tuple(ivs))
        if key not in by_stop or g["score"] > by_stop[key]["score"]:
            by_stop[key] = g
    return list(by_stop.values())


def _refiner_decode_locus(s_seq, lo, hi, strand, L, res, euk, stops,
                          min_cds_len, coding_threshold, min_intron,
                          max_intron, hints, site_threshold, starts,
                          p_cds, p_int, p_other, p_bg, p_start, p_stop,
                          p_don, p_acc, iprior, pp=None):
    """All candidate gene calls inside one active locus on one
    strand: candidate introns -> excision chains (DP + stop-rescue
    walks) -> spliced-transcript ORF scans -> per-stop-edge best
    gene. Alternative starts sharing a stop are arbitrated here so
    each stop emits its single best-supported gene model before the
    contig-wide non-overlap pass."""
    cands = (_refiner_intron_candidates(
        s_seq, lo, hi, min_intron, max_intron, p_don, p_acc, p_int,
        p_cds, hints, site_threshold) if euk else [])
    chains = _refiner_intron_chains(cands, iprior, s_seq=s_seq,
                                    lo=lo, hi=hi, stops=stops)
    intron_ll = {(d, a): ll for ll, d, a in cands}
    hint_xy = list(hints)
    genes = {}
    for chain in chains:
        seq_s, pos = _spliced(s_seq, lo, hi, chain)
        for g in _refiner_orfs(
                seq_s, pos, lo, hi, chain, strand, L, res, stops,
                min_cds_len, s_seq, p_cds, p_int, p_other, p_bg,
                p_start, p_stop, hint_xy, intron_ll, starts, pp=pp):
            stop_edge = g["end"] if strand == "+" else g["start"]
            if (stop_edge not in genes
                    or g["score"] > genes[stop_edge]["score"]):
                genes[stop_edge] = g
    return list(genes.values())
