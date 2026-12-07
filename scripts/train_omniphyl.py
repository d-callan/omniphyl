#!/usr/bin/env python3
"""Train OmniPhyl Tier-0: per-fragment FCGR -> multi-rank taxonomy.

Reads fragments.fna + labels.tsv emitted by fetch_refseq_corpus.py.
FCGRs are computed on the fly in the DataLoader workers (no big tensors
on disk): sequence -> k-mer counts -> quadtree pixel image [1, 2^k, 2^k].

Splits are by *genome accession* so train/val never share a genome.
Optional --holdout-genus-frac holds out whole genera entirely (the
leave-clade-out probe: does the model still call their family/order?).

Deps: torch, numpy. Usage:
  python train_omniphyl.py --fragments ../data/tier0/fragments.fna \
      --labels ../data/tier0/labels.tsv --out ../runs/tier0_v1 \
      --epochs 30 --batch-size 256 --holdout-genus-frac 0.1
"""
import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import (DataLoader, Dataset, DistributedSampler,
                              Sampler)

# Single source of truth for encoders + model classes: the installable
# package in src/omniphyl/. The path insert keeps `python3
# scripts/train_omniphyl.py` (and tests) working without `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omniphyl.encode import (  # noqa: E402
    BASE2DIGIT, MS_KS, VTX,
    HASH_K, HASH_BUCKETS, HASH_PAD, HASH_LEN,
    AA_LETTERS, AA_ALPHA, AA_DIM, AA_EXTRA_DIM, AA_FRAME_DIM, _AA_LUT,
    build_cell_lut, rc_index_map,
    fcgr_encode, fcgr_encode_ms, hash_encode, aa_encode,
    aa_frame_encode, seq_encode, dna_stats_encode,
    sketch_encode, codon_rscu_encode, SKETCH_KS)
from omniphyl.model import (  # noqa: E402
    RANKS, CODING_TARGETS, CONT_TARGETS, REPLICON_CLASSES,
    Block, ResNetEncoder, SeqEncoder, ViTEncoder,
    TreeRankHead, OmniPhyl,
    build_tree, build_flat_priors)


def jitter_seq(s: str, rate: float, seed: int) -> str:
    """Apply Poisson(rate)-distributed point substitutions per position.

    Deterministic in ``seed`` so a jitter sweep is reproducible and a
    given fragment mutates identically across workers. Used at eval to
    probe whether predictions rely on exact long k-mers (instance
    features) or compositional spectrum: one SNP destroys ~k overlapping
    k-mers but leaves GC/codon/dinucleotide statistics nearly unchanged,
    so the accuracy-vs-rate curve traces instance-feature reliance."""
    a = np.frombuffer(s.upper().encode("ascii"), dtype=np.uint8).copy()
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate * len(a))
    if n == 0:
        return s
    pos = rng.choice(len(a), size=min(int(n), len(a)), replace=False)
    pos = pos[np.isin(a[pos], np.frombuffer(b"ACGT", dtype=np.uint8))]
    if len(pos) == 0:
        return s
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    alt = bases[rng.integers(0, 4, len(pos))]
    neq = alt != a[pos]
    while not neq.all():
        redo = np.nonzero(~neq)[0]
        alt[redo] = bases[rng.integers(0, 4, len(redo))]
        neq = alt != a[pos]
    a[pos] = alt
    return a.tobytes().decode("ascii")


PE_LEN = 150    # unmerged paired-end mate length for var-len augment


def varlen_crop(s: str, min_len: int) -> str:
    """Stochastic read-length crop (E2): 70% uniform contiguous
    sub-window in [min_len, |s|]; 30% unmerged paired-end
    (PE_LEN prefix + 'N' + PE_LEN suffix). The 'N' junction breaks
    cross-insert k-mers and codons: both fcgr_encode and aa_encode
    drop windows/codons containing it.
    """
    if len(s) <= min_len:
        return s
    if np.random.random() < 0.3 and len(s) >= 2 * PE_LEN:
        return s[:PE_LEN] + "N" + s[-PE_LEN:]
    L = int(np.random.randint(min_len, len(s) + 1))
    o = int(np.random.randint(0, len(s) - L + 1))
    return s[o:o + L]


def eval_crop_seq(s: str, crop: int = 0, paired: int = 0) -> str:
    """Deterministic eval-time read simulation (E2):
    paired>0 -> prefix/suffix mates of `paired` bases joined by 'N';
    crop>0 -> truncate to the first `crop` bases (150/250bp reads).
    Seqs already <= the target length pass through unchanged.
    """
    if paired and len(s) > 2 * paired:
        return s[:paired] + "N" + s[-paired:]
    if crop and len(s) > crop:
        return s[:crop]
    return s


class GroupTempSampler(Sampler):
    """Per-rank weighted sampler for group temperature rebalancing.

    weight_i = freq(group_i)^(1/T - 1): T=1 is uniform over windows
    (group share proportional to window count, i.e. plain shuffle),
    T->inf gives every group equal expected share. Each rank draws
    n_per_rank indices WITH replacement from a per-(epoch,rank) seed --
    the weighted analogue of DistributedSampler's per-epoch shuffle;
    rank shards may overlap since sampling is stochastic anyway.
    """
    def __init__(self, weights, num_replicas=1, rank=0, seed=0,
                 drop_last=True):
        self.weights = weights
        self.n = (len(weights) // num_replicas if drop_last
                  else -(-len(weights) // num_replicas))
        self.rank, self.seed = rank, seed
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        g = torch.Generator().manual_seed(
            self.seed + self.epoch * 131 + self.rank * 7919)
        yield from torch.multinomial(
            self.weights, self.n, replacement=True,
            generator=g).tolist()

    def __len__(self):
        return self.n


class PairedSpeciesBatchSampler(Sampler):
    """Batch sampler: every batch holds `pairs` windows each from
    batch_size//pairs species (B1 supervised-contrastive positives).

    Species are drawn with replacement in proportion to a per-species
    weight (the summed per-window sampler weights -- group/species
    temperature rebalancing composes unchanged); members are drawn
    uniformly WITHOUT replacement inside a species when enough windows
    exist (distinct loci), else with replacement. Per-(epoch,rank)
    seeded exactly like GroupTempSampler.
    """
    def __init__(self, idx_of_species: dict[int, list],
                 weights: torch.Tensor, batch_size: int, pairs: int = 2,
                 num_replicas: int = 1, rank: int = 0, seed: int = 0):
        self.bins = {int(sp): list(ix)
                     for sp, ix in idx_of_species.items()
                     if sp > 0 and ix}
        self.species = sorted(self.bins)
        self.sp_w = torch.tensor(
            [float(weights[np.asarray(self.bins[s])].sum())
             for s in self.species], dtype=torch.double)
        self.batch_size = batch_size
        self.pairs = pairs
        self.rank, self.seed = rank, seed
        self.epoch = 0
        n_windows = (len(weights) // num_replicas
                     if num_replicas > 1 else len(weights))
        self.n_batches = max(n_windows // batch_size, 1)

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        g = torch.Generator().manual_seed(
            self.seed + self.epoch * 131 + self.rank * 7919)
        rng = np.random.default_rng(self.seed + self.epoch * 977
                                    + self.rank)
        n_draw = self.n_batches * self.batch_size // self.pairs
        draws = torch.multinomial(self.sp_w, n_draw,
                                  replacement=True,
                                  generator=g).tolist()
        i = 0
        for _ in range(self.n_batches):
            batch = []
            for _ in range(self.batch_size // self.pairs):
                bins = self.bins[self.species[draws[i]]]
                i += 1
                take = rng.choice(bins, self.pairs,
                                  replace=len(bins) < self.pairs)
                batch.extend(int(x) for x in take)
            yield batch

    def __len__(self):
        return self.n_batches


def build_param_groups(model: nn.Module, wd: float):
    """Decoupled AdamW groups (A1): classification heads, norms, biases
    and 1-D params get weight_decay=0 so rare-class prototypes and
    gains are never shrunk toward zero between batches that lack the
    class; only trunk conv/linear weight matrices (ndim>=2) keep wd."""
    decay, no_decay = [], []
    m = model.module if hasattr(model, "module") else model
    for name, p in m.named_parameters():
        if (p.ndim < 2 or name.startswith("heads.")
                or name.startswith("tax_neck.")
                or ".norm" in name or name.endswith(".bias")):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0}]


def supcon_loss(z: torch.Tensor, species: torch.Tensor,
                genus: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    """Hard-negative supervised contrastive loss (B1).

    Positives are other rows with the same species id; all other rows
    are negatives with 2x weight on congeneric negatives (same genus,
    different species) -- the pairs the encoder must learn to split.
    Rows with unknown labels contribute neither positives nor
    negatives."""
    zn = F.normalize(z, dim=1)
    sim = zn @ zn.t() / temp
    sp = species[:, None] == species[None, :]
    gn = genus[:, None] == genus[None, :]
    diag = torch.eye(len(zn), dtype=torch.bool, device=zn.device)
    known = (species[:, None] > 0) & (species[None, :] > 0) & ~diag
    pos = sp & known
    # congeneric negatives (same genus, different species) get 2x
    # weight inside the softmax denominator -- the pairs the encoder
    # must learn to split are made twice as hard to be near.
    wneg = torch.where(gn & ~sp, 2.0, 1.0)
    sim = sim.masked_fill(~known, -1e9)
    lse = (wneg * sim.exp()).sum(1, keepdim=True).log()
    logp = sim - lse
    numer = (logp * pos).sum(1)
    npos = pos.sum(1)
    if not (npos > 0).any():
        return zn.sum() * 0.0
    return -(numer / npos.clamp(min=1))[npos > 0].mean()


# A3a rank-graduated taxonomy loss weights (domain..species): species
# takes ~33% of taxonomy gradient instead of ~14% uniform.
RANK_LOSS_W = {r: w for r, w in zip(
    RANKS, (0.4, 0.6, 0.8, 1.0, 1.3, 2.0, 3.0))}


class FragmentDataset(Dataset):
    """Line-offset-indexed FASTA -> (FCGR tensor, per-target label ids)."""

    def __init__(self, fasta: Path, labels: dict[str, dict], k: int,
                 lut: np.ndarray, augment: bool = False, pos: bool = False,
                 targets: list[str] | None = None,
                 cont: dict[str, tuple] | None = None,
                 seq: bool = False, seq_len: int = 500,
                 ms_luts: dict[int, np.ndarray] | None = None,
                 ms_canons: dict[int, np.ndarray] | None = None,
                 aux: set | None = None,
                 hash_canon: np.ndarray | None = None,
                 jitter: float = 0.0,
                 aa_extra: bool = False,
                 var_len_prob: float = 0.0,
                 min_train_len: int = 500,
                 eval_crop: int = 0,
                 eval_paired: int = 0,
                 aa_frame: bool = False,
                 annot: dict | None = None,
                 cache_seqs: bool = False,
                 packed: Path | None = None,
                 dna_stats: bool = False,
                 aa_extra_v2: bool = False,
                 replicon: dict | None = None,
                 sketch_canons: dict | None = None):
        self.fasta = Path(fasta) if fasta else None
        self.k = k
        self.lut = lut
        self.augment = augment
        self.pos = pos
        self.seq = seq
        self.seq_len = seq_len
        self.ms_luts = ms_luts      # set -> multi-scale RC-canonical FCGR
        self.ms_canons = ms_canons
        self.aux = aux or set()   # {"hash","aa","sketch","codon"} aux branches
        self.hash_canon = hash_canon
        self.sketch_canons = sketch_canons
        self.jitter = jitter      # eval-only SNP rate; train keeps 0
        self.aa_extra = aa_extra  # gated aa mode: append frame/stop feats
        self.var_len_prob = var_len_prob   # E2: stochastic crop prob
        self.min_train_len = min_train_len
        self.eval_crop = eval_crop         # E2: deterministic read crop
        self.eval_paired = eval_paired     # E2: paired-end mate length
        self.aa_frame = aa_frame   # E4: emit per-frame aa summary vec
        self.dna_stats = dna_stats     # ToL: window repeat/CpG scalars
        self.aa_extra_v2 = aa_extra_v2  # ToL: 30-d aa_extra features
        self.ids = list(labels.keys())
        self.targets = targets if targets is not None else RANKS

        # Positional label arrays. __getitem__ runs inside forked
        # DataLoader workers: positional reads touch shared read-only
        # pages, while per-fid dict lookups write refcounts and
        # copy-on-write-duplicate the whole label store in every worker
        # (~400 GB RSS measured at 5.7M rows x 8 workers on Vista GH).
        n = len(self.ids)
        annot_w = (ANNOT_BASE + annot["_k"] + (1 if annot["_k"] else 0)
                   if annot is not None else 0)
        self._lab = np.empty((n, len(self.targets)), dtype=np.int64)
        self._cont = np.full((n, 2), -1.0, dtype=np.float32)
        self._annot = (np.full((n, annot_w), -1.0, dtype=np.float32)
                       if annot is not None else None)
        self._rep = (np.full(n, -1.0, dtype=np.float32)
                    if replicon is not None else None)
        for i, (fid, m) in enumerate(labels.items()):
            for j, t in enumerate(self.targets):
                self._lab[i, j] = m.get(t, 0)
            if cont and fid in cont:
                self._cont[i] = cont[fid]
            if self._annot is not None and fid in annot:
                self._annot[i] = annot[fid]
            if self._rep is not None and fid in replicon:
                self._rep[i] = replicon[fid]
        del labels, cont, annot, replicon
        self._packed_mm = self._packed_off = None
        self._packed_row: dict[str, int] = {}
        if packed is not None:
            # Zero-copy mmap corpus (scripts/pack_corpus.py): sequences
            # are served straight from the OS page cache -- shared
            # across DataLoader workers AND DDP ranks, no per-process
            # RAM duplication.
            packed = Path(packed)
            self._packed_row = {
                fid: i for i, fid in enumerate(
                    (packed / "seq_ids.txt").read_text().splitlines())}
            self._packed_off = np.load(packed / "seq_offsets.npy",
                                       mmap_mode="r")
            self._packed_mm = np.memmap(packed / "seqs.u8",
                                        dtype=np.uint8, mode="r")
            self.offsets = {}
        else:
            idx_path = self.fasta.with_suffix(
                self.fasta.suffix + ".idx.json")
            if idx_path.exists():
                self.offsets = json.loads(idx_path.read_text())
            else:
                self.offsets = self._build_index(idx_path)
        # Optional in-RAM sequence store: one concatenated bytes blob plus
        # per-fid (start, len) offsets. Replaces per-sample open()+seek()
        # reads -- on 2-core VMs the syscall+decode overhead dominates the
        # dataloader (~6ms/frag) and starves the GPU. A single sequential
        # pass loads 900k x ~500bp fragments in <1GB; worker processes
        # share the blob copy-on-write. --packed supersedes it entirely.
        self._seq_blob: bytes | None = None
        self._seq_pos: dict[str, tuple[int, int]] = {}
        if cache_seqs and packed is None:
            self._load_seqs()

        # Positional sequence index, same shared-page rationale as the
        # label arrays. Column 0 is the packed row / FASTA byte offset /
        # blob start; column 1 is the blob length.
        src = (self._packed_row if self._packed_mm is not None
               else self._seq_pos if self._seq_blob is not None
               else self.offsets)
        self._pos = np.asarray([src[f] for f in self.ids],
                               dtype=np.int64)
        if self._pos.ndim == 1:
            self._pos = self._pos[:, None]

    def _build_index(self, idx_path: Path):
        offsets = {}
        with open(self.fasta, "rb") as f:
            pos = f.tell()
            line = f.readline()
            while line:
                if line.startswith(b">"):
                    fid = line[1:].strip().decode()
                    offsets[fid] = pos
                pos = f.tell()
                line = f.readline()
        try:
            idx_path.write_text(json.dumps(offsets))
            print(f"indexed {len(offsets)} records -> {idx_path}")
        except OSError:
            # fasta dir may be read-only (mounted corpus); the in-memory
            # index is still valid, we just can't cache it to disk.
            print(f"indexed {len(offsets)} records (cache write skipped: "
                  f"{idx_path} not writable)")
        return offsets

    # Optional in-RAM sequence store: one concatenated bytes blob plus
    # per-fid (start, len) offsets. Replaces per-sample open()+seek()
    # reads -- on 2-core VMs the syscall+decode overhead dominates the
    # dataloader (~6ms/frag) and starves the GPU. A single sequential
    # pass loads 900k x ~500bp fragments in <1GB; worker processes
    # share the blob copy-on-write.

    def _load_seqs(self):
        """One sequential pass storing every needed record in memory."""
        wanted = set(self.ids)
        parts: list[bytes] = []
        pos: dict[str, tuple[int, int]] = {}
        cursor = 0
        fid = None
        with open(self.fasta, "rb") as f:
            for line in f:
                if line.startswith(b">"):
                    fid = line[1:].strip().decode()
                elif fid in wanted:
                    chunk = line.strip()
                    if fid not in pos:
                        pos[fid] = (cursor, 0)
                    parts.append(chunk)
                    cursor += len(chunk)
                    st, ln = pos[fid]
                    pos[fid] = (st, ln + len(chunk))
        missing = wanted - set(pos)
        if missing:
            raise KeyError(f"{len(missing)} frag_ids absent from "
                           f"{self.fasta} (first: {sorted(missing)[0]})")
        self._seq_blob = b"".join(parts)
        self._seq_pos = pos
        self.offsets = {}  # release the line-offset index
        print(f"cached {len(pos)} sequences "
              f"({len(self._seq_blob) / 2**20:.0f} MiB)")

    def _seq_from_pos(self, pos) -> str:
        """Read the record at a packed row, blob (start, len), or FASTA
        byte offset, depending on the configured backend."""
        if self._packed_mm is not None:
            return bytes(self._packed_mm[
                self._packed_off[pos]:self._packed_off[pos + 1]]
            ).decode("ascii")
        if self._seq_blob is not None:
            st, ln = pos
            return self._seq_blob[st:st + ln].decode("ascii")
        with open(self.fasta, "rb") as f:
            f.seek(int(pos))
            f.readline()  # header
            chunks = []
            for line in f:
                if line.startswith(b">"):
                    break
                chunks.append(line.strip())
        return b"".join(chunks).decode("ascii")

    def _read_seq_at(self, i: int) -> str:
        """Positional read -- the DataLoader hot path."""
        pos = self._pos[i]
        return self._seq_from_pos(pos if pos.shape[-1] > 1 else pos[0])

    def _read_seq(self, fid: str) -> str:
        """fid-keyed read retained for eval/tests; not worker-hot."""
        if self._packed_mm is not None:
            pos = self._packed_row[fid]
        elif self._seq_blob is not None:
            pos = self._seq_pos[fid]
        else:
            pos = self.offsets[fid]
        return self._seq_from_pos(pos)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        s = self._read_seq_at(i)
        perm = np.random.permutation(4) if self.augment else None
        if perm is not None:
            # Permute at the SEQUENCE level so every encoder — FCGR
            # image, hash k-mers, AA histogram, frame summary — sees
            # the same permuted molecule. Digit-remap inside
            # fcgr_encode alone would leave the aux branches encoding
            # the unpermuted sequence (mismatched input branches).
            tbl = str.maketrans("ACGTacgt",
                                "".join("ACGT"[d] for d in perm) * 2)
            s = s.translate(tbl)
            perm = None
        if self.jitter:
            s = jitter_seq(s, self.jitter,
                           zlib.crc32(self.ids[i].encode("ascii")))
        cropped = False
        if self.var_len_prob and np.random.random() < self.var_len_prob:
            n0 = len(s)
            s = varlen_crop(s, self.min_train_len)
            # varlen_crop passes through unchanged when len(s) <= min_len
            cropped = len(s) != n0
        if self.eval_crop or self.eval_paired:
            s = eval_crop_seq(s, self.eval_crop, self.eval_paired)
        img = (seq_encode(s, self.seq_len, perm) if self.seq
               else fcgr_encode_ms(s, self.ms_luts, self.ms_canons,
                                   perm=perm, pos=self.pos)
               if self.ms_luts is not None
               else fcgr_encode(s, self.k, self.lut, perm, self.pos))
        lab = self._lab[i]
        c = tuple(self._cont[i])  # -1 = unlabeled/missing
        x = torch.from_numpy(img)
        if self.aux:
            x = {"x": x}
            if "hash" in self.aux:
                x["hash"] = torch.from_numpy(hash_encode(s, self.hash_canon))
            if "aa" in self.aux:
                x["aa"] = torch.from_numpy(
                    aa_encode(s, self.aa_extra, v2=self.aa_extra_v2))
            if "sketch" in self.aux:
                x["sketch"] = torch.from_numpy(
                    sketch_encode(s, self.sketch_canons))
            if "codon" in self.aux:
                x["codon"] = torch.from_numpy(codon_rscu_encode(s))
        if self.aa_frame:
            if not isinstance(x, dict):
                x = {"x": x}
            x["aa_frame"] = torch.from_numpy(aa_frame_encode(s))
        if self.dna_stats:
            if not isinstance(x, dict):
                x = {"x": x}
            x["dna_stats"] = torch.from_numpy(dna_stats_encode(s))
        if self._annot is not None:
            c = c + tuple(self._annot[i])
        if cropped:
            # The crop shifts reading frame by (offset % 3), moves or
            # drops structural transitions, and the coding fraction was
            # measured on the full window — every window-derived target
            # (coding_frac, boundary, offset, region, frame, flags,
            # domains) is wrong for the cropped read. Mask them all to
            # the -1 unlabeled sentinel the losses already respect.
            c = (-1.0,) * len(c)
        if self._rep is not None:
            # replicon is a contig-level property, NOT window-derived:
            # appended AFTER the crop-mask so it survives cropping.
            c = c + (self._rep[i],)
        return (x, torch.from_numpy(lab),
                torch.tensor(c, dtype=torch.float32))




def load_labels(path: Path) -> dict[str, dict]:
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[r["frag_id"]] = r
    return rows


def encode_cont_labels(rows: dict[str, dict]) -> dict[str, tuple]:
    """frag_id -> (coding_frac, boundary_offset), -1.0 when absent.

    Boundary flag is NOT stored: it is derived at loss time as
    0 < coding_frac < 1, matching the candidacy semantics in
    docs/annotation-cascade.md. Missing/non-numeric/out-of-range
    values become -1.0 and are masked out of the loss.
    """
    out = {}
    for fid, m in rows.items():
        vals = []
        for col in ("coding_frac", "boundary_offset"):
            try:
                v = float(m.get(col, "") or -1.0)
            except (TypeError, ValueError):
                v = -1.0
            vals.append(v if 0 <= v <= 1 else -1.0)
        out[fid] = tuple(vals)
    return out


ANNOT_BASE = 9   # region_fracs(4) + active_frame(1) + struct_flags(4)


def encode_replicon_labels(rows: dict[str, dict]) -> dict[str, float]:
    """frag_id -> replicon class id (float for the yc channel) or -1.0.

    Labels come from the labels.tsv ``replicon`` column emitted by
    fetch_refseq_corpus.py (GFF genome= attributes / seqid provenance).
    """
    out = {}
    for fid, m in rows.items():
        v = m.get("replicon", "")
        out[fid] = (float(REPLICON_CLASSES.index(v))
                    if v in REPLICON_CLASSES else -1.0)
    return out


def encode_annot_labels(rows: dict[str, dict],
                        domain_vocab: dict | None = None
                        ) -> dict[str, tuple]:
    """frag_id -> (r_coding, r_intron, r_rna, r_intergenic,
                   active_frame, f_start, f_stop, f_donor, f_acceptor,
                   dom_0..K-1, dom_mask)  for the P3 annotation heads.

    -1.0 marks unlabeled dims (masked out of each loss).  domain_ids
    uses a trailing mask column because the column distinguishes three
    states: 'NA'/absent = no annotation (mask off), '' = annotated, no
    domains (all-negative label), 'IPR..,PF..' = multi-hot positive.
    out["_k"] carries K so callers can build a matching default row.
    """
    domain_vocab = domain_vocab or {}
    K = len(domain_vocab)
    out: dict[str, tuple] = {}
    for fid, m in rows.items():
        vals, ok = [], True
        for col in ("coding_frac", "intron_frac", "rna_frac"):
            v = m.get(col, "")
            if v in ("", "NA", None):
                ok = False
                break
            vals.append(float(v))
        region = ([vals[0], vals[1], vals[2],
                   max(0.0, 1.0 - sum(vals))] if ok else [-1.0] * 4)
        fv = m.get("active_frame", "")
        frame = float(int(fv)) if fv not in ("", "NA", None) else -1.0
        sv = m.get("struct_flags", "")
        flags = ([float((int(sv) >> b) & 1) for b in range(4)]
                 if sv not in ("", "NA", None) else [-1.0] * 4)
        doms: list[float] = []
        dm: list[float] = []
        if K:
            dv = m.get("domain_ids")
            if dv is None or dv == "NA":
                doms, dm = [0.0] * K, [-1.0]
            else:
                dm = [1.0]
                pos = {t for t in dv.split(",") if t}
                doms = [1.0 if i in pos else 0.0 for i in domain_vocab]
        out[fid] = tuple(region + [frame] + flags + doms + dm)
    out["_k"] = K
    return out


def build_split(meta: dict[str, dict], val_frac: float, genus_holdout: float,
                seed: int, frag_val: float = 0.0, legacy: bool = False):
    """(val_accs, holdout_genera, val_frags).

    frag_val > 0 withholds a CONTIGUOUS span of ~frag_val fragments from
    every train-side accession as within-genome validation. Contiguous,
    not random: interleaved holdout leaks through near-identical
    neighbouring windows, whereas a held-out region tests whether the
    class signature persists in unsampled sequence context. This is what
    gives singleton-species genomes (one assembly, so genome-level val
    can never pair them) species-level val coverage."""
    rng = random.Random(seed)
    # genomes whose requested rank was unresolved in taxonomy are
    # test-only: never trained on, always held out (OOD probe set)
    forced_val = {m["accession"] for m in meta.values()
                  if m.get("rank_unresolved") == "1"}
    # genbank-sourced genomes are train-only: their taxonomy is
    # submitter-declared (no RefSeq QC), so keeping the held-out set
    # purely RefSeq keeps the benchmark clean when measuring whether
    # genbank augmentation helps underrepresented groups
    forced_train = {m["accession"] for m in meta.values()
                    if m.get("seq_source") == "genbank"}
    forced_val -= forced_train
    gb_genera = {m["genus"] for m in meta.values()
                 if m["accession"] in forced_train}
    all_accs = sorted({m["accession"] for m in meta.values()}
                      - forced_val - forced_train)
    n_val = max(1, int(len(all_accs) * val_frac)) if val_frac > 0 else 0
    if legacy:
        accs_shuf = list(all_accs)
        rng.shuffle(accs_shuf)
        val_accs = set(accs_shuf[:n_val]) | forced_val
    else:
        acc_genus: dict[str, str] = {}
        acc_species: dict[str, str] = {}
        for m in meta.values():
            a = m["accession"]
            if a not in acc_genus:
                acc_genus[a] = m.get("genus", "")
                acc_species[a] = m.get("species", "")
        genus_accs: dict[str, set[str]] = defaultdict(set)
        species_accs: dict[str, set[str]] = defaultdict(set)
        for a, g in acc_genus.items():
            if g:
                genus_accs[g].add(a)
        for a, s in acc_species.items():
            if s:
                species_accs[s].add(a)
        # Prefer holding out genomes whose genus has >=2 assemblies so val_accs
        # does not silently orphan singleton genera from the training vocab
        # (holdout_genera owns open-set genus evaluation). Within multi-genome
        # genera, prioritize multi-assembly species and keep >=1 assembly per
        # genus/species in train.
        multi_sp = [a for a in all_accs
                    if len(genus_accs.get(acc_genus[a], ())) >= 2
                    and len(species_accs.get(acc_species[a], ())) >= 2]
        single_sp_multi_g = [a for a in all_accs
                             if len(genus_accs.get(acc_genus[a], ())) >= 2
                             and len(species_accs.get(acc_species[a], ())) < 2]
        single_g = [a for a in all_accs
                    if len(genus_accs.get(acc_genus[a], ())) < 2]
        rng.shuffle(multi_sp)
        rng.shuffle(single_sp_multi_g)
        rng.shuffle(single_g)
        g_rem = {g: len(s) for g, s in genus_accs.items()}
        s_rem = {s: len(ac) for s, ac in species_accs.items()}
        # Two validation strata get separate quotas: multi-assembly
        # species (val_within_species — an unseen assembly of a trained
        # species) and single-assembly species (val_novel_species — the
        # species is entirely absent from train). A single shared queue
        # lets multi-assembly candidates starve the species-novelty
        # stratum on species-rich corpora (Plan 2 corpus contract), so
        # multi_sp is capped at half the val budget here.
        n_multi = min(len(multi_sp), max(1, n_val // 2))
        picked: list[str] = []
        deferred: list[str] = []
        for a in multi_sp:
            if len(picked) >= n_multi:
                break
            g, s = acc_genus[a], acc_species[a]
            if g and g_rem.get(g, 0) <= 1:
                deferred.append(a)
                continue
            if s and len(species_accs.get(s, ())) >= 2 and s_rem.get(s, 0) <= 1:
                deferred.append(a)
                continue
            picked.append(a)
            if g:
                g_rem[g] -= 1
            if s:
                s_rem[s] -= 1
        for a in single_sp_multi_g:
            if len(picked) >= n_val:
                break
            g = acc_genus[a]
            if g and g_rem.get(g, 0) <= 1:
                continue
            picked.append(a)
            if g:
                g_rem[g] -= 1
        for a in deferred + single_g:
            if len(picked) >= n_val:
                break
            picked.append(a)
        val_accs = set(picked) | forced_val

    holdout_genera = set()
    if genus_holdout > 0:
        # genera containing any train-only (genbank) member are excluded:
        # holding one out would drag its genbank members into val anyway
        train_genera = sorted({m["genus"] for m in meta.values()
                               if m["genus"] and m["genus"] not in gb_genera
                               and m["accession"] not in val_accs})
        holdout_genera = set(rng.sample(
            train_genera, max(1, int(len(train_genera) * genus_holdout))))

    val_frags: set = set()
    if frag_val > 0:
        acc_genus: dict[str, str] = {}
        by_acc_seq: dict[str, dict[str, list]] = defaultdict(
            lambda: defaultdict(list))
        for fid, m in meta.items():
            acc = m["accession"]
            acc_genus.setdefault(acc, m.get("genus", ""))
            by_acc_seq[acc][m.get("seqid", "")].append(
                (fid, int(m.get("start") or 0)))
        for acc, seqs in by_acc_seq.items():
            if acc in val_accs or acc_genus.get(acc) in holdout_genera:
                continue
            big = max(seqs.values(), key=len)
            big.sort(key=lambda t: t[1])
            w = int(round(len(big) * frag_val))
            if w < 1 or len(big) <= w:
                continue  # too few windows to spare
            i0 = rng.randint(0, len(big) - w)
            val_frags.update(fid for fid, _ in big[i0:i0 + w])
    return val_accs, holdout_genera, val_frags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fragments", type=Path, default=None,
                    help="fragments.fna (required unless --packed)")
    ap.add_argument("--labels", type=Path, default=None,
                    help="labels.tsv (default <packed>/labels.tsv)")
    ap.add_argument("--packed", type=Path, default=None,
                    help="packed corpus dir from pack_corpus.py "
                         "(seqs.u8 + seq_offsets.npy + seq_ids.txt); "
                         "zero-copy mmap, supersedes --cache-seqs")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.05,
                    help="fraction of genomes held out for val")
    ap.add_argument("--holdout-genus-frac", type=float, default=0.02,
                    help="fraction of train genera moved to val entirely "
                         "(leave-clade-out probe)")
    ap.add_argument("--frag-val", type=float, default=0.05,
                    help="fraction of each train genome's windows withheld "
                         "as one contiguous span for within-genome val "
                         "(species coverage for singleton-species genomes)")
    ap.add_argument("--group-sample-temp", type=float, default=1.0,
                    help="temperature on group window-frequency for the "
                         "train sampler: weight = freq(group)^(1/T - 1). "
                         "T=1 proportional (default), T>1 flattens "
                         "dominant groups toward equal shares")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--vertex-permute-augment", action="store_true",
                    help="randomly permute CGR corner vertices per fragment "
                         "(label-preserving augmentation)")
    ap.add_argument("--pos-channels", action="store_true",
                    help="add mean-CGR-(x,y) channels per cell "
                         "(PhageCGRNet positional features)")
    ap.add_argument("--backbone", choices=["resnet", "vit", "seq", "msfcgr"],
                    default="resnet",
                    help="encoder: resnet=FCGR CNN (default), vit=FCGR "
                         "global attention, seq=1D CNN over one-hot bases "
                         "(keeps motif/positional info FCGR discards), "
                         "msfcgr=RC-canonical k4/5/6 pyramid + "
                         "quadtree-aligned 2x2 resnet (A2)")
    ap.add_argument("--aux", type=str, default="",
                    help="comma list of extra input branches fused into "
                         "the latent (A3): hash=canonical 11-mer "
                         "EmbeddingBag, aa=6-frame AA 3-mer spectrum")
    ap.add_argument("--stem-stride", type=int, default=2,
                    help="resnet stem conv stride; 1 keeps full FCGR "
                         "resolution (stride-2 merges each k-mer's "
                         "terminal-base digit on both grid axes)")
    ap.add_argument("--seq-len", type=int, default=500,
                    help="pad/truncate fragments to this length for "
                         "--backbone seq")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="dropout on the encoder latent before heads")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="CE label smoothing; keeps softmax confidence "
                         "honest for the abstention metric")
    ap.add_argument("--wd", type=float, default=1e-4,
                    help="AdamW weight decay (default 1e-4)")
    ap.add_argument("--head", choices=["flat", "tree"], default="flat",
                    help="tree = cosine-prototype heads with sibling-"
                         "conditional softmax + prior logit adjustment")
    ap.add_argument("--prior-tau", type=float, default=1.0,
                    help="tau for the tau*log(nu) sibling-prior offset "
                         "(tree head, applied during training only)")
    ap.add_argument("--flat-prior-tau", type=float, default=0.0,
                    help="tau for unconditional prior logit adjustment on "
                         "FLAT heads: adds tau*log(nu) to logits inside "
                         "the training cross-entropy only (Menon et al. "
                         "2021); raw logits stay prior-balanced at eval")
    ap.add_argument("--aa-mode", choices=["plain", "bottleneck", "gated"],
                    default="plain",
                    help="aa aux fusion: plain concat; bottleneck forces a "
                         "64-d compress; gated adds a z_dna-driven scalar "
                         "gate + 18-d frame/stop features and moves "
                         "coding_frac onto a z_dna-only head")
    ap.add_argument("--aa-drop", type=float, default=0.0,
                    help="per-sample Bernoulli prob of zeroing the gated "
                         "aa branch during training (branch dropout)")
    ap.add_argument("--min-train-len", type=int, default=500,
                    help="E2: shortest stochastic sub-window when "
                         "--var-len-prob > 0")
    ap.add_argument("--var-len-prob", type=float, default=0.0,
                    help="E2: per-fragment prob of applying a variable "
                         "length crop (70% contiguous sub-window, 30% "
                         "unmerged paired-end) during training")
    ap.add_argument("--region-head", action="store_true",
                    help="DEPRECATED: retired. The 4-way window-level "
                         "[coding, intron, rna, intergenic] composition "
                         "head was unlearnable for long-intron interiors "
                         "(dead weight: intron-vs-intergenic is a context "
                         "decision, resolved in the decoder DAG). The flag "
                         "is accepted but ignored; older checkpoints "
                         "trained with it still load and decode.")
    ap.add_argument("--struct-head", action="store_true",
                    help="E4: add active_frame (8-way) + struct_flags "
                         "(4-bit) heads on cat([z, 144-d per-frame aa "
                         "summary]); emits x['aa_frame']")
    ap.add_argument("--domain-head-k", type=int, default=0,
                    help="E5: add a K-way multi-label domains head over "
                         "the top-K IPR/PF ids seen on >=20 train windows")
    ap.add_argument("--annot-weight", type=float, default=0.25,
                    help="gradient weight on the optional annotation-head "
                         "loss group (region_fracs, active_frame, "
                         "struct_flags, domains) relative to the "
                         "unit-weight taxonomy+continuous group")
    ap.add_argument("--annot-ctx", action="store_true",
                    help="condition annotation heads on detached "
                         "posteriors: domain-class probs feed "
                         "region/domains/struct heads and region probs "
                         "feed domains/struct (cross-task context with "
                         "no gradient path)")
    ap.add_argument("--cache-seqs", action="store_true",
                    help="load all fragment sequences into RAM once "
                         "(one sequential FASTA pass) instead of "
                         "open()+seek() per sample per epoch; ~1GB per "
                         "900k x 500bp fragments, removes the dataloader "
                         "bottleneck on low-core remote VMs")
    ap.add_argument("--head-bottleneck", type=int, default=0,
                    help="ToL: bottleneck flat rank heads whose class "
                         "count exceeds --bottleneck-min-classes to "
                         "Linear->LN->GELU->Linear(latent->B->C). "
                         "Recommended 256 when species > 8192")
    ap.add_argument("--bottleneck-min-classes", type=int, default=8192,
                    help="minimum class count before --head-bottleneck "
                         "applies to a rank head")
    ap.add_argument("--replicon-head", action="store_true",
                    help="4-way replicon head {nuclear_or_chrom, "
                         "mitochondrion, plastid, plasmid_or_viral} "
                         "from the labels.tsv replicon column")
    ap.add_argument("--dna-stats", action="store_true",
                    help="fuse 8 window-level repeat/CpG complexity "
                         "scalars into the latent (ToL repeat-rich "
                         "vertebrate/plant windows)")
    ap.add_argument("--aa-extra-v2", action="store_true",
                    help="widen the gated aa frame-summary tail from "
                         "18 to 30 dims (TGA-only ORF frac + AGA/AGG "
                         "density per frame; ciliate/mito code signal)")
    ap.add_argument("--codon-usage", action="store_true",
                    help="enable the 'codon' aux branch (B3a): 64-d "
                         "frame-weighted RSCU vector appended to the "
                         "gated aa branch; requires --aux ...aa")
    ap.add_argument("--warmup-epochs", type=float, default=0.0,
                    help="linear LR warmup epochs before cosine decay "
                         "(A1); stepped per optimizer step")
    ap.add_argument("--decoupled-wd", action="store_true",
                    help="A1: weight_decay=0 on heads/norms/biases; "
                         "trunk conv/linear weights keep --wd")
    ap.add_argument("--cosine-head", action="store_true",
                    help="A2: L2-normalized cosine-prototype taxonomy "
                         "heads + residual tax_neck")
    ap.add_argument("--rank-loss-weights", action="store_true",
                    help="A3a: rank-graduated taxonomy loss weights "
                         "[0.4..3.0]; annotation share capped at 0.20")
    ap.add_argument("--sibling-species-head", action="store_true",
                    help="A3b: exact within-true-genus sibling CE on "
                         "the species head (congener margin loss)")
    ap.add_argument("--pairs-per-species", type=int, default=0,
                    help="B1: >0 enables PairedSpeciesBatchSampler "
                         "(N windows/species per batch for supcon)")
    ap.add_argument("--supcon-weight", type=float, default=0.0,
                    help="B1: hard-negative supervised-contrastive "
                         "weight on z_tax (0 = off)")
    ap.add_argument("--species-sample-temp", type=float, default=0.0,
                    help="D1: per-species window-count rebalance "
                         "composed with --group-sample-temp (0 = off)")
    ap.add_argument("--amp", choices=["none", "fp16", "bf16", "auto"],
                    default="auto",
                    help="mixed precision: auto = bf16 on capability "
                         ">=8.0, fp16 on older GPUs, none on CPU")
    ap.add_argument("--resume", type=Path, default=None,
                    help="checkpoint to resume training from "
                         "(restores optimizer/scheduler/epoch/best)")
    ap.add_argument("--resume-auto", action="store_true",
                    help="resume <out>/last.pt when it exists, else "
                         "no-op (idempotent SLURM/Kaggle retries)")
    ap.add_argument("--arch-config", type=Path, default=None,
                    help="locked arch JSON (e.g. docs/tol-arch-locked.json); "
                         "its stage1 block becomes the defaults for the "
                         "matching CLI flags (explicit flags still win)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    # --arch-config defaults must resolve BEFORE parse_args so explicit
    # CLI flags still override the locked defaults.
    pre_args, _ = ap.parse_known_args()
    if pre_args.arch_config:
        blk = json.loads(pre_args.arch_config.read_text()).get("stage1", {})
        defaults = {}
        for k, v in blk.items():
            k = {"dna_complexity_stats": "dna_stats"}.get(k, k)
            if isinstance(v, list):
                v = ",".join(v) if k == "aux" else None
            if v is not None:
                defaults[k] = v
        ap.set_defaults(**defaults)
    args = ap.parse_args()
    if args.region_head:
        print("WARNING: --region-head is retired (intron-vs-intergenic "
              "is resolved in the decoder, not per-window); ignoring.",
              file=sys.stderr)
        args.region_head = False
    if args.packed is None and args.fragments is None:
        ap.error("--fragments is required unless --packed DIR is given")
    labels_path = (args.labels
                   or (args.packed / "labels.tsv" if args.packed else None))
    if labels_path is None:
        ap.error("--labels is required when the packed dir lacks labels.tsv")

    # --- DDP setup: torchrun/SLURM env vars; single-process when absent -
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world > 1
    if ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
    is_main = rank == 0

    def log(*a, **k):
        if is_main:
            print(*a, **k)

    def _mem_report(tag):
        # /proc-based RSS probe (no deps): rank0 main, its forked
        # workers, and node headroom. Added to diagnose the recurring
        # mid-epoch SIGKILL at ~175 GB on 4-node gh runs.
        if not is_main:
            return
        try:
            me = str(os.getpid())
            kids = []
            for p in os.listdir("/proc"):
                if not p.isdigit() or p == me:
                    continue
                try:
                    with open(f"/proc/{p}/stat") as fh:
                        st = fh.read()
                    if st.rsplit(")", 1)[1].split()[1] == me:
                        kids.append(p)
                except Exception:
                    continue
            mine = kidsum = 0
            for q in [me] + kids:
                try:
                    with open(f"/proc/{q}/status") as fh:
                        for ln in fh:
                            if ln.startswith("VmRSS"):
                                if q == me:
                                    mine = int(ln.split()[1])
                                else:
                                    kidsum += int(ln.split()[1])
                                break
                except Exception:
                    pass
            avail = 0
            with open("/proc/meminfo") as fh:
                for ln in fh:
                    if ln.startswith("MemAvailable"):
                        avail = int(ln.split()[1])
                        break
            log(f"mem[{tag}] main {mine/2**20:.1f}G "
                f"kids {len(kids)} {kidsum/2**20:.1f}G "
                f"avail {avail/2**20:.1f}G")
        except Exception as e:
            log(f"mem[{tag}] report failed: {e}")

    cuda_ok = torch.cuda.is_available() and not args.cpu
    device = (torch.device("cuda", local_rank) if cuda_ok and ddp
              else "cuda" if cuda_ok else "cpu")
    torch.manual_seed(args.seed + rank)
    args.out.mkdir(parents=True, exist_ok=True)

    meta = load_labels(labels_path)
    val_accs, holdout_genera, val_frags = build_split(
        meta, args.val_frac, args.holdout_genus_frac, args.seed,
        frag_val=args.frag_val)
    log(f"{len(val_accs)} val genomes, "
        f"{len(holdout_genera)} holdout genera, "
        f"{len(val_frags)} frag-val windows")

    def is_val(fid, m):
        return (m["accession"] in val_accs
                or m["genus"] in holdout_genera
                or fid in val_frags)

    train_meta = {k: v for k, v in meta.items() if not is_val(k, v)}
    val_meta = {k: v for k, v in meta.items() if is_val(k, v)}
    log(f"frags: {len(train_meta)} train / {len(val_meta)} val")

    # vocab from TRAIN rows only; val rows outside vocab -> -1 (unknown)
    vocab = {r: {} for r in RANKS}
    for m in train_meta.values():
        for r in RANKS:
            name = m.get(r, "")
            if name and name not in vocab[r]:
                vocab[r][name] = len(vocab[r])
    cls_targets = RANKS
    all_targets = cls_targets + CONT_TARGETS
    n_classes = {r: len(vocab[r]) + 1 for r in cls_targets}  # +1 = unknown
    n_classes.update({t: 1 for t in CONT_TARGETS})  # scalar heads
    # build_tree is computed for every head: the sibling priors drive
    # TreeRankHead, while parent_of is saved into the checkpoint so the
    # evaluator can reconcile flat-head calls along the taxonomy tree
    # at inference without retraining.
    tree = build_tree(train_meta, vocab, cls_targets)
    flat_priors = build_flat_priors(train_meta, vocab, cls_targets)

    def encode_labels(rows):
        out = {}
        for fid, m in rows.items():
            rec = {r: vocab[r].get(m.get(r, ""), -1)
                   if m.get(r, "") else -1 for r in cls_targets}
            # +1 offset unknown->0: shift all ids by 1 so 0 = unknown class
            out[fid] = {r: (v + 1 if v >= 0 else 0) for r, v in rec.items()}
        return out

    lut = build_cell_lut(args.k)
    cont_train = encode_cont_labels(train_meta)
    cont_val = encode_cont_labels(val_meta)

    # P3 annotation labels. domain_vocab comes from TRAIN rows only and
    # requires >=20 windows per domain so the multi-label head is not
    # fitted to singleton noise. The annot tuple is appended to yc when
    # any of the three heads is enabled.
    annot_any = (args.region_head or args.struct_head
                 or args.domain_head_k > 0)
    domain_vocab: dict[str, int] = {}
    annot_train = annot_val = None
    if annot_any:
        if args.domain_head_k:
            from collections import Counter
            cnt: Counter = Counter()
            for m in train_meta.values():
                dv = m.get("domain_ids")
                if dv and dv != "NA":
                    cnt.update(t for t in dv.split(",") if t)
            domain_vocab = {
                d: i for i, (d, c) in enumerate(cnt.most_common())
                if c >= 20 and i < args.domain_head_k}
            print(f"domain head: {len(domain_vocab)} of "
                  f"{args.domain_head_k} slots filled")
        annot_train = encode_annot_labels(train_meta, domain_vocab)
        annot_val = encode_annot_labels(val_meta, domain_vocab)
    annot_w = (ANNOT_BASE + len(domain_vocab)
               + (1 if domain_vocab else 0))
    rep_train = rep_val = None
    if args.replicon_head:
        rep_train = encode_replicon_labels(train_meta)
        rep_val = encode_replicon_labels(val_meta)
        n_rep = sum(1 for v in rep_train.values() if v >= 0)
        log(f"replicon head: {n_rep} labeled windows "
            f"({len(REPLICON_CLASSES)} classes)")

    use_seq = args.backbone == "seq"
    ms_maps = ({k: build_cell_lut(k) for k in MS_KS},
               {k: rc_index_map(k) for k in MS_KS}) \
        if args.backbone == "msfcgr" else (None, None)
    # --codon-usage is implemented as the 'codon' aux branch so the
    # checkpoint's aux string alone records the feature (FeatureEncoder
    # at inference keys off aux); it feeds the aa branch, not its own
    # latent slot.
    if args.codon_usage and "codon" not in args.aux.split(","):
        args.aux = (args.aux + ",codon").strip(",")
    aux = {a for a in args.aux.split(",") if a}
    hash_canon = rc_index_map(HASH_K) if "hash" in aux else None
    sketch_canons = ({kk: rc_index_map(kk) for kk in SKETCH_KS}
                     if "sketch" in aux else None)
    aa_extra = args.aa_mode == "gated"
    train_ds = FragmentDataset(args.fragments, encode_labels(train_meta),
                               args.k, lut,
                               augment=args.vertex_permute_augment,
                               pos=args.pos_channels,
                               targets=cls_targets, cont=cont_train,
                               seq=use_seq, seq_len=args.seq_len,
                               ms_luts=ms_maps[0], ms_canons=ms_maps[1],
                               aux=aux, hash_canon=hash_canon,
                               aa_extra=aa_extra,
                               var_len_prob=args.var_len_prob,
                               min_train_len=args.min_train_len,
                               aa_frame=args.struct_head,
                               annot=annot_train,
                               cache_seqs=args.cache_seqs,
                               packed=args.packed,
                               dna_stats=args.dna_stats,
                               aa_extra_v2=args.aa_extra_v2,
                               replicon=rep_train,
                               sketch_canons=sketch_canons)
    val_ds = FragmentDataset(args.fragments, encode_labels(val_meta),
                             args.k, lut, pos=args.pos_channels,
                             targets=cls_targets, cont=cont_val,
                             seq=use_seq, seq_len=args.seq_len,
                             ms_luts=ms_maps[0], ms_canons=ms_maps[1],
                             aux=aux, hash_canon=hash_canon,
                             aa_extra=aa_extra,
                             aa_frame=args.struct_head,
                             annot=annot_val,
                             cache_seqs=args.cache_seqs,
                             packed=args.packed,
                             dna_stats=args.dna_stats,
                             aa_extra_v2=args.aa_extra_v2,
                             replicon=rep_val,
                             sketch_canons=sketch_canons)
    pin = cuda_ok
    w = None
    if args.group_sample_temp != 1.0 or args.species_sample_temp > 0 \
            or args.pairs_per_species > 0:
        gfreq = Counter(m.get("group", "?")
                        for m in train_meta.values())
        ex = (1.0 / args.group_sample_temp - 1.0
              if args.group_sample_temp != 1.0 else 0.0)
        w = torch.tensor(
            [gfreq[train_meta[fid].get("group", "?")] ** ex
             for fid in train_ds.ids], dtype=torch.double)
        if args.species_sample_temp > 0:
            spfreq = Counter(train_meta[fid].get("species", "?")
                             for fid in train_ds.ids)
            ex_s = 1.0 / args.species_sample_temp - 1.0
            w = w * torch.tensor(
                [spfreq[train_meta[fid].get("species", "?")] ** ex_s
                 for fid in train_ds.ids], dtype=torch.double)
    pair_sampler = None
    if args.pairs_per_species > 0:
        # bins of dataset indices per encoded species label; windows
        # with unknown species never form positives
        enc_lab = train_ds._lab[:, cls_targets.index("species")] \
            if hasattr(train_ds, "_lab") else None
        bins: dict[int, list] = {}
        if enc_lab is not None:
            for i, sp in enumerate(enc_lab.tolist()):
                if sp > 0:
                    bins.setdefault(int(sp), []).append(i)
        pair_sampler = PairedSpeciesBatchSampler(
            bins, w if w is not None else torch.ones(
                len(train_ds), dtype=torch.double),
            args.batch_size, pairs=args.pairs_per_species,
            num_replicas=world, rank=rank, seed=args.seed)
    if w is not None:
        train_sampler = GroupTempSampler(w, world, rank, args.seed)
    else:
        train_sampler = (DistributedSampler(
            train_ds, num_replicas=world, rank=rank, shuffle=True,
            seed=args.seed, drop_last=True) if ddp else None)
    val_sampler = (DistributedSampler(
        val_ds, num_replicas=world, rank=rank, shuffle=False)
        if ddp else None)
    # Free the per-row dict stores before worker fork: the datasets
    # index positional arrays now, and the dicts would otherwise sit
    # resident in every inherited worker address space.
    del (meta, train_meta, val_meta, cont_train, cont_val,
         annot_train, annot_val, rep_train, rep_val)
    gc.collect()
    # Then freeze every surviving object into the permanent GC
    # generation: forked dataloader workers run their own cyclic GC,
    # which otherwise writes gc_refs headers into pages inherited from
    # the parent and slowly copy-on-write-duplicates the whole heap in
    # each worker (SIGKILL at ~175 GB observed mid-epoch with 16
    # workers). Frozen objects are never scanned, so their pages stay
    # shared. Must run BEFORE the first DataLoader iteration -- workers
    # fork lazily on iter(), not at construction.
    gc.freeze()
    _mem_report("init")

    if pair_sampler is not None:
        train_ld = DataLoader(train_ds, batch_sampler=pair_sampler,
                              num_workers=args.num_workers,
                              pin_memory=pin,
                              persistent_workers=args.num_workers > 0)
    else:
        train_ld = DataLoader(train_ds, args.batch_size,
                              shuffle=train_sampler is None,
                              sampler=train_sampler,
                              num_workers=args.num_workers,
                              drop_last=True,
                              pin_memory=pin,
                              persistent_workers=args.num_workers > 0)
    # Val workers fork lazily on first iter() at the epoch boundary and
    # persist for the run's lifetime; each carries ~2G private RSS
    # (interpreter + COW-dirtied shared pages) measured on Vista GH
    # nodes (~125G usable). A train-sized val fleet doubled the
    # process count at ep 001 and pushed nodes into OOM -- cap it.
    val_workers = min(4, args.num_workers)
    val_ld = DataLoader(val_ds, args.batch_size, shuffle=False,
                        sampler=val_sampler,
                        num_workers=val_workers, pin_memory=pin,
                        persistent_workers=val_workers > 0)

    base_ch = len(MS_KS) if args.backbone == "msfcgr" else 1
    model = OmniPhyl(n_classes, args.width,
                     cin=base_ch + 2 if args.pos_channels else base_ch,
                     backbone=args.backbone, side=1 << args.k,
                     targets=all_targets, dropout=args.dropout,
                     stem_stride=args.stem_stride,
                     head=args.head, tree=tree if args.head == "tree" else None,
                     aux=aux, aa_mode=args.aa_mode,
                     aa_drop=args.aa_drop,
                     region_head=args.region_head,
                     struct_head=args.struct_head,
                     domain_k=len(domain_vocab),
                     annot_ctx=args.annot_ctx,
                     head_bottleneck=args.head_bottleneck,
                     bottleneck_min_classes=args.bottleneck_min_classes,
                     replicon_head=args.replicon_head,
                     dna_stats=args.dna_stats,
                     aa_extra_v2=args.aa_extra_v2,
                     cosine_head=args.cosine_head).to(device)
    opt = (torch.optim.AdamW(build_param_groups(model, args.wd),
                             lr=args.lr)
           if args.decoupled_wd
           else torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.wd))
    steps = len(train_ld) * args.epochs
    warm = int(args.warmup_epochs * len(train_ld))
    if warm > 0:
        # LinearLR(0.05 -> 1.0 over warmup) multiplied by the existing
        # cosine schedule; one scheduler stepped per optimizer step.
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, 0.05 + 0.95 * s / warm)
            * 0.5 * (1 + math.cos(math.pi * s / steps)))
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    # selective-CE heads: flat heads above the bottleneck threshold
    # compute logits on labeled rows only (sel_mask in forward)
    sel_heads = ({t for t in cls_targets
                  if n_classes[t] > args.bottleneck_min_classes}
                 if args.head == "flat" and args.head_bottleneck else set())
    amp_mode = args.amp
    if amp_mode == "auto":
        amp_mode = ("bf16" if cuda_ok
                    and torch.cuda.get_device_capability() >= (8, 0)
                    else "fp16" if cuda_ok else "none")
    amp_dtype = {"fp16": torch.float16,
                 "bf16": torch.bfloat16}.get(amp_mode, torch.bfloat16)
    amp_on = cuda_ok and amp_mode != "none"
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_on
                                                   and amp_mode == "fp16"))
    if ddp:
        model = (DDP(model, device_ids=[local_rank])
                 if cuda_ok else DDP(model))
    raw_model = model.module if hasattr(model, "module") else model

    # --- resume ---------------------------------------------------------
    start_ep = 0
    best = 0.0
    resume_path = None
    if args.resume:
        resume_path = Path(args.resume)
    elif args.resume_auto and (args.out / "last.pt").exists():
        resume_path = args.out / "last.pt"
    if resume_path:
        ck = torch.load(resume_path, map_location="cpu",
                        weights_only=False)
        raw_model.load_state_dict(ck["model"])
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
            for st in opt.state.values():
                for kk, v in st.items():
                    if isinstance(v, torch.Tensor):
                        st[kk] = v.to(device)
        if ck.get("scheduler"):
            sched.load_state_dict(ck["scheduler"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck.get("epoch", 0))
        best = float(ck.get("best_metric")
                     or ck.get("val_mean_acc") or 0.0)
        log(f"resumed {resume_path} at epoch {start_ep} "
            f"(best {best:.3f})")

    # A3b: within-true-genus sibling CE support. sib_ids maps genus
    # class id -> LongTensor of congener species ids; sib_pos maps
    # species class id -> its position inside that tensor. Built once
    # from the checkpoint's parent_of map.
    sib_ids_dev: dict = {}
    sib_pos = None
    sp_parent_dev = None
    if args.sibling_species_head and "species" in cls_targets:
        po_sp = tree["parent_of"]["species"].tolist()
        nsp = n_classes["species"]
        sib_groups: dict[int, list] = {}
        for c, g in enumerate(po_sp):
            if g > 0:
                sib_groups.setdefault(g, []).append(c)
        sib_ids_dev = {g: torch.tensor(v, dtype=torch.long,
                                       device=device)
                       for g, v in sib_groups.items() if len(v) >= 2}
        sib_pos = torch.full((nsp,), -1, dtype=torch.long)
        for g, v in sib_ids_dev.items():
            for j, c in enumerate(v.tolist()):
                sib_pos[c] = j
        sib_pos = sib_pos.to(device)
        sp_parent_dev = torch.tensor(po_sp, dtype=torch.long,
                                     device=device)
        log(f"sibling-species head: {len(sib_ids_dev)} genera with "
            f">=2 congeners")

    # Device-resident tensors reused across all batches — hoisting them
    # out of the loop avoids a host->device transfer (and implicit sync)
    # per batch per rank.
    flat_priors_dev = ({t: flat_priors[t].to(device)
                        for t in cls_targets}
                       if args.flat_prior_tau > 0 else {})
    struct_pos_w = torch.tensor([5., 5., 8., 8.], device=device)

    def run(loader, train=True):
        model.train(train)
        # All epoch statistics accumulate on-device; host conversion
        # happens once at the end, so the batch loop issues zero
        # cudaStreamSynchronize calls beyond the ones autocast already
        # needs for grad updates.
        tot_loss_t = torch.zeros((), device=device)
        tot_n = 0
        correct = defaultdict(lambda: torch.zeros((), device=device))
        total = defaultdict(lambda: torch.zeros((), device=device))
        frac_err = torch.zeros((), device=device)
        frac_n = torch.zeros((), device=device)
        bnd_ok = torch.zeros((), device=device)
        bnd_n = torch.zeros((), device=device)
        off_err = torch.zeros((), device=device)
        off_n = torch.zeros((), device=device)
        # per-head annotation metrics (eval only): these are the
        # numbers the gene decoder actually depends on -- a global
        # val loss cannot reveal a dead donor/acceptor flag head.
        frame_ok = torch.zeros((), device=device)
        frame_n = torch.zeros((), device=device)
        fl_tp = torch.zeros((), device=device)
        fl_fp = torch.zeros((), device=device)
        fl_fn = torch.zeros((), device=device)
        for it_i, (x, y, yc) in enumerate(loader):
            if train and it_i % 500 == 0:
                _mem_report(f"it{it_i}")
            if isinstance(x, dict):
                x = {kk: v.to(device) for kk, v in x.items()}
            else:
                x = x.to(device)
            y, yc = y.to(device), yc.to(device)
            # selective CE: bottlenecked heads only compute logits for
            # rows whose labels are present — a 120k-class species head
            # never materializes [B, C] on fully-masked rows
            sel_mask = ({t: (y[:, i] != 0)
                         for i, t in enumerate(cls_targets)
                         if t in sel_heads} if sel_heads else None)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                z, logits = model(x, sel_mask=sel_mask)
                # optional P3 annotation-head losses are collected
                # separately so they can be scaled by --annot-weight
                # without diluting the taxonomy/cont group
                annot_terms: list = []
                term_w: list = []
                if args.head == "tree":
                    # sibling-conditional NLL with prior offset; the
                    # conditional softmax is the training target while
                    # accuracy below still reads the chained marginals
                    clp = model.cond_logps(z, tau=args.prior_tau)
                    terms = []
                    for i, t in enumerate(cls_targets):
                        m = y[:, i] != 0
                        if not m.any():
                            continue
                        ce = -clp[t][m].gather(
                            1, (y[m, i] - 1)[:, None]).squeeze(1)
                        if args.label_smoothing:
                            ce = ((1 - args.label_smoothing) * ce
                                  - args.label_smoothing
                                  * clp[t][m].mean(1))
                        terms.append(ce.mean())
                        term_w.append(RANK_LOSS_W.get(t, 1.0))
                else:
                    # flat-prior logit adjustment applies at train AND
                    # eval: the model's raw outputs are prior-negated
                    # (raw = posterior - tau*lp), so every consumer —
                    # loss, val acc, best-ckpt selection, eval_pilot —
                    # must score in the same adjusted space.
                    if args.flat_prior_tau > 0:
                        for t in cls_targets:
                            logits[t] = logits[t] + args.flat_prior_tau \
                                * flat_priors_dev[t]
                    # skip heads whose batch labels are all masked —
                    # cross_entropy(ignore_index=0) returns NaN there (val
                    # batches whose rank labels are entirely out-of-vocab)
                    terms = []
                    for i, t in enumerate(cls_targets):
                        m = y[:, i] != 0
                        if not m.any():
                            continue
                        if sel_mask and t in sel_mask:
                            # logits[t] holds only the masked rows
                            terms.append(F.cross_entropy(
                                logits[t], y[m, i], ignore_index=0,
                                label_smoothing=args.label_smoothing))
                        else:
                            terms.append(F.cross_entropy(
                                logits[t], y[:, i], ignore_index=0,
                                label_smoothing=args.label_smoothing))
                        term_w.append(RANK_LOSS_W.get(t, 1.0))
                    # A3b: congener-margin CE -- softmax restricted to
                    # the true genus's sibling species, forcing the
                    # head to separate same-genus sisters explicitly.
                    if (train and sib_ids_dev
                            and "species" in logits):
                        si = cls_targets.index("species")
                        ys = (y[y[:, si] != 0, si]
                              if sel_mask and "species" in sel_mask
                              else y[:, si])
                        gp = sp_parent_dev[ys.clamp(min=0)]
                        for g in gp.unique().tolist():
                            ids = sib_ids_dev.get(int(g))
                            if ids is None:
                                continue
                            rows = (ys > 0) & (gp == g)
                            if not rows.any():
                                continue
                            sub = logits["species"][rows][:, ids]
                            terms.append(F.cross_entropy(
                                sub, sib_pos[ys[rows]],
                                ignore_index=-1))
                            term_w.append(1.0)
                fm = yc[:, 0] >= 0          # coding_frac label present
                btgt = ((yc[:, 0] > 0) & (yc[:, 0] < 1)).float()
                if fm.any():
                    terms.append(F.binary_cross_entropy_with_logits(
                        logits["coding_frac"][:, 0][fm], yc[fm, 0]))
                    terms.append(F.binary_cross_entropy_with_logits(
                        logits["boundary"][:, 0][fm], btgt[fm]))
                    term_w.extend((1.0, 1.0))
                om = yc[:, 1] >= 0          # boundary_offset label present
                if om.any():
                    terms.append(F.mse_loss(torch.sigmoid(
                        logits["offset"][:, 0][om]), yc[om, 1]))
                    term_w.append(1.0)
                # B1: same-species pull / congeneric push on z_tax
                # (all_gathered across DDP ranks; local rows keep grads)
                if train and args.supcon_weight > 0:
                    zn = raw_model._z_tax
                    if zn is None:
                        zn = z
                    si = cls_targets.index("species")
                    gi = cls_targets.index("genus") \
                        if "genus" in cls_targets else si
                    ysp, ygn = y[:, si], y[:, gi]
                    if ddp:
                        zl = [torch.zeros_like(zn)
                              for _ in range(world)]
                        dist.all_gather(zl, zn.detach())
                        zl[rank] = zn
                        zn = torch.cat(zl)
                        sp_l = [torch.zeros_like(ysp)
                                for _ in range(world)]
                        gn_l = [torch.zeros_like(ygn)
                                for _ in range(world)]
                        dist.all_gather(sp_l, ysp)
                        dist.all_gather(gn_l, ygn)
                        ysp, ygn = torch.cat(sp_l), torch.cat(gn_l)
                    terms.append(args.supcon_weight
                                 * supcon_loss(zn, ysp, ygn))
                    term_w.append(1.0)
                if "replicon" in logits and yc.size(1) > 2:
                    rm2 = yc[:, -1] >= 0
                    if rm2.any():
                        annot_terms.append(F.cross_entropy(
                            logits["replicon"][rm2],
                            yc[rm2, -1].long()))
                if annot_any:               # P3 annotation columns
                    ya = yc[:, 2:2 + annot_w]
                    if "region_fracs" in logits:
                        rm = ya[:, 0] >= 0
                        if rm.any():
                            # soft-CE on the composition simplex; pure
                            # non-coding windows are inverse-prior
                            # upweighted (91% coding imbalance)
                            pr = F.log_softmax(
                                logits["region_fracs"][rm], 1)
                            w = torch.where(
                                ya[rm, 0] < 0.1, 3.0, 1.0)
                            annot_terms.append(
                                -(w[:, None] * ya[rm, :4]
                                  * pr).sum(1).mean())
                    if "active_frame" in logits:
                        fm2 = ya[:, 4] >= 0
                        if fm2.any():
                            annot_terms.append(F.cross_entropy(
                                logits["active_frame"][fm2],
                                ya[fm2, 4].long()))
                    if "struct_flags" in logits:
                        sm = ya[:, 5] >= 0
                        if sm.any():
                            annot_terms.append(
                                F.binary_cross_entropy_with_logits(
                                    logits["struct_flags"][sm],
                                    ya[sm, 5:9],
                                    pos_weight=struct_pos_w))
                    if "domains" in logits:
                        dm = ya[:, -1] >= 0
                        if dm.any():
                            K = logits["domains"].size(1)
                            annot_terms.append(
                                F.binary_cross_entropy_with_logits(
                                    logits["domains"][dm],
                                    ya[dm, ANNOT_BASE:
                                       ANNOT_BASE + K]))
                if not terms and not annot_terms:
                    continue
                # taxonomy + the always-on continuous heads keep unit
                # weight, so enabling annotation heads can never dilute
                # their gradient share; the optional annotation group is
                # scaled by --annot-weight as a single block. With
                # --rank-loss-weights (A3a) the mean becomes a weighted
                # mean (species = 3.0) and the annotation block is
                # capped at a 0.20 share of the total loss.
                if args.rank_loss_weights:
                    if terms:
                        wt = torch.tensor(term_w, device=z.device)
                        loss = (torch.stack(terms) * wt).sum() / wt.sum()
                    else:
                        loss = z.new_zeros(())
                    if annot_terms:
                        loss = (0.8 * loss + 0.2 * torch.stack(
                            annot_terms).mean())
                else:
                    loss = (torch.stack(terms).mean() if terms
                            else z.new_zeros(()))
                    if annot_terms:
                        loss = loss + args.annot_weight * torch.stack(
                            annot_terms).mean()
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
            # Batch size from y: x may be a dict (len() would count
            # keys, not samples).
            bsz = y.size(0)
            tot_loss_t += loss.detach() * bsz
            tot_n += bsz
            if not train:
                # Per-rank accuracies + annotation extras are only
                # consumed by the caller on the val pass — computing
                # them in train mode wastes a full argmax over the
                # 12k-class species head per batch and forces host
                # syncs the training loop never uses.
                for i, t in enumerate(cls_targets):
                    m = y[:, i] != 0  # unknown/NA labels excluded
                    total[t] += m.sum()
                    if sel_mask and t in sel_mask:
                        # logits[t] rows are already the masked rows
                        correct[t] += (logits[t].argmax(1)
                                       == y[:, i][m]).sum()
                    else:
                        correct[t] += (logits[t].argmax(1)[m]
                                       == y[:, i][m]).sum()
                if fm.any():
                    p_frac = torch.sigmoid(logits["coding_frac"][:, 0][fm])
                    frac_err += (p_frac - yc[fm, 0]).detach().abs().sum()
                    frac_n += fm.sum()
                    p_bnd = torch.sigmoid(logits["boundary"][:, 0][fm]) > 0.5
                    bnd_ok += (p_bnd == btgt[fm].bool()).sum()
                    bnd_n += fm.sum()
                if om.any():
                    p_off = torch.sigmoid(logits["offset"][:, 0][om])
                    off_err += (p_off - yc[om, 1]).detach().abs().sum()
                    off_n += om.sum()
                if yc.size(1) > 2:
                    ya = yc[:, 2:]
                    if "active_frame" in logits:
                        lm = ya[:, 4] >= 0
                        frame_ok += (logits["active_frame"].argmax(1)[lm]
                                     == ya[lm, 4]).sum()
                        frame_n += lm.sum()
                    if "struct_flags" in logits:
                        lm = ya[:, 5] >= 0
                        pr = (torch.sigmoid(
                            logits["struct_flags"][lm]) > 0.5)
                        tg = ya[lm, 5:9] > 0.5
                        fl_tp += (pr & tg).sum()
                        fl_fp += (pr & ~tg).sum()
                        fl_fn += (~pr & tg).sum()
        if train:
            return float(tot_loss_t) / max(tot_n, 1), {}, {}
        accs = {t: (float(correct[t]) / max(float(total[t]), 1))
                for t in cls_targets}
        tp, fp, fn = float(fl_tp), float(fl_fp), float(fl_fn)
        extras = {
            "frac_mae": float(frac_err) / max(float(frac_n), 1),
            "boundary_acc": float(bnd_ok) / max(float(bnd_n), 1),
            "offset_mae": float(off_err) / max(float(off_n), 1),
            "frame_acc": float(frame_ok) / max(float(frame_n), 1),
            "flags_p": tp / max(tp + fp, 1),
            "flags_r": tp / max(tp + fn, 1),
        }
        return float(tot_loss_t) / max(tot_n, 1), accs, extras

    for ep in range(start_ep + 1, args.epochs + 1):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(ep)
            if pair_sampler is not None:
                pair_sampler.set_epoch(ep)
        tr_loss, _, _ = run(train_ld, train=True)
        va_loss, accs, extras = run(val_ld, train=False)
        msg = "  ".join(f"{t}:{a:.3f}" for t, a in accs.items())
        xmsg = "  ".join(f"{t}:{v:.3f}" for t, v in extras.items())
        log(f"ep {ep:03d} train {tr_loss:.4f} val {va_loss:.4f} | "
            f"{msg} | {xmsg} | {time.time()-t0:.0f}s")
        _mem_report(f"ep {ep:03d}")
        mean_acc = float(np.mean(list(accs.values())))
        if not is_main:
            best = max(best, mean_acc)
            continue
        # portability contract: unwrap DDP, strip "_orig_mod."/"module."
        # prefixes, and store fp32 CPU weights so checkpoints load
        # identically on x86_64, aarch64, CUDA, ROCm and MPS
        sd = {k: (v.detach().to("cpu", torch.float32)
                  if v.is_floating_point() else v.detach().cpu())
              for k, v in raw_model.state_dict().items()}
        ckpt = {"model": sd, "vocab": vocab,
                "k": args.k, "targets": all_targets, "epoch": ep,
                "val_mean_acc": mean_acc,
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": (scaler.state_dict() if amp_mode == "fp16"
                           else None),
                "best_metric": max(best, mean_acc),
                "args": {k: str(v) if isinstance(v, Path) else v
                         for k, v in vars(args).items()}}
        # parent_of + flat priors are saved for every head so
        # eval_pilot can do cross-rank tree reconciliation and
        # prior diagnostics without rebuilding them from labels.tsv
        ckpt["tree"] = {
            "parent_of": {r: tree["parent_of"][r].tolist()
                          for r in cls_targets},
            "log_prior": {r: tree["log_prior"][r].tolist()
                          for r in cls_targets},
            "ancestor_of": {r: tree["ancestor_of"][r].tolist()
                            for r in cls_targets}}
        ckpt["flat_log_prior"] = {
            r: flat_priors[r].tolist() for r in cls_targets}
        if domain_vocab:
            ckpt["domain_vocab"] = domain_vocab
        # Atomic per-epoch checkpoint: if the kernel is killed mid-save
        # (Kaggle 12h cap), last.pt still holds the previous complete
        # epoch rather than a truncated file.
        tmp_ck = args.out / "last.pt.tmp"
        torch.save(ckpt, tmp_ck)
        tmp_ck.replace(args.out / "last.pt")
        if mean_acc > best:
            best = mean_acc
            tmp_ck = args.out / "best.pt.tmp"
            torch.save(ckpt, tmp_ck)
            tmp_ck.replace(args.out / "best.pt")
    if is_main:
        (args.out / "vocab.json").write_text(json.dumps(vocab, indent=1))
        log(f"done. best mean val acc {best:.3f} -> {args.out}/best.pt")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
