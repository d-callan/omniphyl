"""omniphyl profile — reference-free taxonomic + functional profiling.

Modes (docs/inference-plan.md §4):
  contig    - assembly contigs/scaffolds windowed like annotate; per-
              contig reconciled calls; abundance = fraction of BASES.
  precontig - raw reads assembled into local unitigs ("pre-contigs") by
              canonical-kmer clustering + greedy overlap-layout merge;
              windows pooled per unit. abundance = fraction of READS.
  raw       - each read a unit (truncated/padded to model length);
              abundance = fraction of READS.

Abundance is *sequence* abundance (bases or reads), NOT cell/genome-copy
abundance — the report says so explicitly.

Per-unit pooled predictions go beyond taxonomy: coding probability
(coding_frac mean), dominant active frame (active_frame head), Pfam /
InterPro domain hits (domains head), and an in-frame translated peptide
for units the model believes are coding.
"""
from __future__ import annotations

import gzip
import heapq
import json
import shutil
import tempfile
import time
from array import array
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .encode import _AA_LUT, AA_LETTERS, BASE2DIGIT
from .io import iter_paired_sequences, iter_sequences, revcomp
from .model import OmniPhylPredictor, entropy_window_weights

MAX_INPUT = 500          # model input budget (HASH_LEN bound)

# coding status thresholds on the mean sigmoid coding_frac of a unit's
# windows: deliberate gap between the labels because fragment-level
# coding estimates are noisy at read scale.
CODING_HI = 0.5
CODING_LO = 0.3


# ------------------------------------------------------- k-mer utils ---


def _kmer_ids(seq: str, k: int = 21) -> np.ndarray:
    """Canonical k-mer id per valid position (raw — intra-seq dupes
    kept). Clustering dedupes (kmer, read) pairs globally via one
    argsort, which is much cheaper than a Python set() per read."""
    codes = BASE2DIGIT[np.frombuffer(seq.upper().encode("ascii", "replace"),
                                     dtype=np.uint8)]
    if len(codes) < k:
        return np.empty(0, dtype=np.int64)
    win = np.lib.stride_tricks.sliding_window_view(codes, k)
    w = win[(win >= 0).all(axis=1)]
    if not len(w):
        return np.empty(0, dtype=np.int64)
    pow4 = 4 ** np.arange(k - 1, -1, -1, dtype=np.int64)
    idx = (w * pow4).sum(1)
    ridx = ((3 - w[:, ::-1]) * pow4).sum(1)
    return np.minimum(idx, ridx)


def _canon_kmers(seq: str, k: int = 21) -> set:
    """Canonical (min of fwd/RC) base-4 k-mer ids for a sequence."""
    return set(_kmer_ids(seq, k).tolist())


# ------------------------------------------------ pre-contig assembly --


def _overlap_len(a: str, b: str, k: int = 21,
                 min_id: float = 0.90) -> int:
    """Longest suffix-prefix overlap of `a` onto `b` (>=k, identity
    >= min_id), or 0. Vectorized per candidate length."""
    la, lb = len(a), len(b)
    maxl = min(la, lb)
    if maxl < k:
        return 0
    A = np.frombuffer(a.encode("ascii", "replace"), dtype=np.uint8)
    B = np.frombuffer(b.encode("ascii", "replace"), dtype=np.uint8)
    best = 0
    for L in range(k, maxl + 1):
        if int((A[la - L:] == B[:L]).sum()) >= min_id * L:
            best = L
    return best


def _end_anchors(seq: str, flank: int = 200, k: int = 15) -> tuple:
    """(head, tail) canonical k-mer sets over the sequence's ends.

    Any true >= k overlap must share an anchor; used to prune the
    O(n^2) overlap scan. Short anchor k (15) tolerates mismatch-dense
    overlaps that would erase all 21-mer anchors."""
    return (_canon_kmers(seq[:flank], k), _canon_kmers(seq[-flank:], k))


def assemble_cluster(seqs: list[str], k: int = 21, min_overlap: int = 30,
                     min_id: float = 0.90) -> list[str]:
    """Greedy overlap-layout merge of one cluster's reads -> unitig(s).

    Best-overlap-first via a lazy edge heap: candidate a->b edges
    (a-tail shares an anchor with b-head) are scored once; each merge
    bumps a per-item version so stale heap entries are skipped, and
    only the merged item's edges are rescanned. revcomp(b)'s head
    anchors ARE b's tail anchors (canonical kmers are rc-invariant),
    so both orientations cost one anchor pair. Returns one or more
    merged sequences -- an edge-connected cluster can still resolve
    into disjoint contigs (insertion gap / divergent haplotype), and
    reads fully contained in a contig simply stay separate units.
    """
    items = [s.upper() for s in seqs]
    anc = [_end_anchors(s) for s in items]      # (head, tail)
    alive = [True] * len(items)
    ver = [0] * len(items)
    heap: list[tuple] = []

    def scan_edges(i: int):
        """Push all valid i->j edges (both b orientations) for item i."""
        for j in range(len(items)):
            if j == i or not alive[j]:
                continue
            a_tail = anc[i][1]
            # b fwd: b-head; b rc: rc-head anchors == b-tail anchors
            for b_rc in (False, True):
                bh = anc[j][1] if b_rc else anc[j][0]
                if not (a_tail & bh):
                    continue
                bb = revcomp(items[j]) if b_rc else items[j]
                L = _overlap_len(items[i], bb, k, min_id)
                if L >= min_overlap:
                    heapq.heappush(
                        heap, (-L, i, j, b_rc, ver[i]))

    for i in range(len(items)):
        scan_edges(i)

    while heap:
        negs, i, j, b_rc, v = heapq.heappop(heap)
        if not (alive[i] and alive[j]) or ver[i] != v:
            continue                                  # stale
        L = -negs
        bb = revcomp(items[j]) if b_rc else items[j]
        items[i] = items[i] + bb[L:]
        anc[i] = _end_anchors(items[i])
        alive[j] = False
        ver[i] += 1
        scan_edges(i)

    return [s for s, a in zip(items, alive) if a]


def _kmer_base_entropy(kid: int, k: int = 21) -> float:
    """Per-base Shannon entropy (bits) of a base-4 k-mer id.

    Homopolymers sit at 0, near-homopolymers and short-period
    satellites well below ~1.2. These k-mers legitimately occur in
    many unrelated reads, so they chain clusters the way a masked
    high-frequency k-mer would — but at small n they stay under the
    frequency cap, which is why the cap alone is not enough."""
    c1 = c2 = c3 = c4 = 0
    for _ in range(k):
        d = kid & 3
        if d == 0:
            c1 += 1
        elif d == 1:
            c2 += 1
        elif d == 2:
            c3 += 1
        else:
            c4 += 1
        kid >>= 2
    h = 0.0
    for c in (c1, c2, c3, c4):
        if c:
            p = c / k
            h -= p * np.log2(p)
    return h


def _kmer_base_entropy_arr(kids: np.ndarray, k: int = 21) -> np.ndarray:
    """Vectorized `_kmer_base_entropy` over an int64 k-mer-id array."""
    u = kids.astype(np.uint64)
    digs = (u[:, None]
            >> np.arange(0, 2 * k, 2, dtype=np.uint64)[None, :]) & 3
    cnt = np.stack([(digs == b).sum(1) for b in range(4)], 1) / k
    return -(cnt * np.log2(np.where(cnt > 0, cnt, 1.0))).sum(1)


# k-mers below this per-base entropy never seed a shared-kmer edge;
# ~8 bits total across a 21-mer masks homopolymers and short-period
# runs while keeping ordinary genomic k-mers (~1.7-2.0 bits/base).
KMER_MIN_ENTROPY = 0.4

# Floor for the frequency cap: cap must stay above min_shared or
# every k-mer shared by >= min_shared reads is masked and clustering
# degenerates to singletons on small inputs (n * max_kmer_freq < 3).
MIN_FREQ_CAP = 8

# Hard bound on pair emission per k-mer: a group of m reads yields
# m(m-1)/2 pairs, so beyond a few hundred members the edge dict
# explodes combinatorially. Groups this large under the cap are
# near-universal anyway; skipping is cheaper than partial emission
# because partial pair order would bias clustering toward read order.
MAX_GROUP_MEMBERS = 200

# Safety bound on reads per cluster: NOT an evidence parameter. A real
# pileup locus may legitimately chain thousands of reads; clusters must
# never be split just because they grew large (downstream `screen`
# verdicts measure distinct k-mer breadth, not unit count, so cluster
# granularity cannot affect calls). This cap only protects against
# pathological connectivity blobs (e.g. adapter-chimeric reads) whose
# member lists would otherwise be unbounded in RAM.
CLUSTER_MEMBER_CAP = 100_000

# Distinct member seqs fed to the overlap assembler per cluster -- the
# actual memory/compute bound. Identical (PCR-duplicate) reads
# contribute nothing to assembly, and a few hundred distinct seqs tile
# any realistic pre-contig; extra members still count fully as
# evidence weight.
ASSEMBLE_INPUT_MAX = 256


def _assembly_input(seqs: list[str], cap: int = ASSEMBLE_INPUT_MAX
                    ) -> list[str]:
    """Dedup + bound the member seqs handed to the overlap assembler.

    Deterministic: keeps first occurrences on dedup, then takes an
    even stride sample over read order so the selection spreads across
    the locus rather than clipping one end."""
    uniq = list(dict.fromkeys(seqs))
    if len(uniq) <= cap:
        return uniq
    step = len(uniq) / cap
    return [uniq[int(i * step)] for i in range(cap)]


def cluster_reads(ids: list[str], seqs: list[str], k: int = 21,
                  min_shared: int = 2, max_kmer_freq: float = 0.10,
                  max_cluster_reads: int = CLUSTER_MEMBER_CAP,
                  min_overlap: int = 30,
                  assemble: bool = True
                  ) -> list[tuple[list[str], list[str]]]:
    """Shared-kmer clustering -> per-cluster assembled unit sequences.

    Union-find over reads sharing >= min_shared canonical k-mers; a
    union is only allowed while the merged cluster stays under
    max_cluster_reads -- a pathological-blob safety bound
    (CLUSTER_MEMBER_CAP), deliberately set far above any real locus so
    clusters are never split at pileup depth. K-mers
    occurring in > max_kmer_freq of reads are masked (repeats /
    universal markers would chain unrelated loci); low-complexity
    k-mers are additionally masked by base entropy so homopolymer
    runs can't chain reads that slip under the cap. Each cluster is
    then overlap-assembled; returns (member_ids, [assembled seqs]) --
    usually one seq, more when assembly splits into disjoint contigs.

    Single-sort design: an earlier version held per-read k-mer sets +
    a kmer->reads dict over ALL distinct kmers, which needed tens of
    GB at ~400k reads (SIGKILL on Kaggle). Here all (kmer, read) pairs
    go into two flat int64 arrays; one argsort groups equal kmers, an
    adjacent-pair dedup makes each read count a kmer once, run lengths
    are the frequencies, and only non-singleton capped groups emit
    member pairs. Peak ~ n * read-kmers * ~30 B — a few GB at 400k
    reads vs ~30 GB before.
    """
    n = len(seqs)
    ka, ra = [], []
    for i, s in enumerate(seqs):
        kids = _kmer_ids(s, k)
        if kids.size:
            ka.append(kids)
            ra.append(np.full(kids.size, i, dtype=np.int32))
    shared: dict[tuple[int, int], int] = defaultdict(int)
    cap = max(MIN_FREQ_CAP, int(max_kmer_freq * n))
    if ka:
        km = np.concatenate(ka)
        rd = np.concatenate(ra)
        del ka, ra
        order = np.argsort(km)
        km, rd = km[order], rd[order]
        del order
        # dedupe adjacent (kmer, read) repeats — a read counts a kmer
        # once regardless of how many positions it occurs at
        keep = np.r_[True, (km[1:] != km[:-1]) | (rd[1:] != rd[:-1])]
        km, rd = km[keep], rd[keep]
        del keep
        starts = np.flatnonzero(np.r_[True, km[1:] != km[:-1]])
        ends = np.r_[starts[1:], len(km)]
        # per-kmer base entropy mask: decode the k-mer id once per
        # distinct group (groups surviving the caps are small)
        ent = _kmer_base_entropy_arr(km[starts], k)
        del km
        # groups > MAX_GROUP_MEMBERS are combinatorially skipped (the
        # edge dict is O(m^2) per k-mer; near-cap groups at metagenome
        # n are universal anyway)
        for st, en, e in zip(starts.tolist(), ends.tolist(), ent):
            m = en - st
            if (m < 2 or m > cap or m > MAX_GROUP_MEMBERS
                    or e < KMER_MIN_ENTROPY):
                continue
            mem = rd[st:en]
            for a_i in range(m):
                ia = int(mem[a_i])
                for b_i in range(a_i + 1, m):
                    ib = int(mem[b_i])
                    # canonical orientation: within-group read order is
                    # arbitrary (unstable sort), so unordered pairs
                    # must not split their count across (i,j)/(j,i)
                    shared[(ia, ib) if ia < ib else (ib, ia)] += 1

    parent = list(range(n))
    size = [1] * n                     # cluster READ count

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (i, j), cnt in sorted(shared.items(),
                              key=lambda kv: (-kv[1], kv[0])):
        if cnt < min_shared:
            continue
        ri_, rj_ = find(i), find(j)
        if ri_ == rj_:
            continue
        if size[ri_] + size[rj_] > max_cluster_reads:
            continue
        parent[rj_] = ri_
        size[ri_] += size[rj_]

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    out = []
    for members in groups.values():
        if len(members) == 1 or not assemble:
            # singleton, or pool-reads mode: emit member reads as-is
            out.append(([ids[i] for i in members],
                        [seqs[i] for i in members]))
        else:
            out.append(([ids[i] for i in members],
                        assemble_cluster(
                            _assembly_input([seqs[i] for i in members]),
                            min_overlap=min_overlap)))
    return out


# ---------------------------------------------------------------------


# on-disk record for one (canonical k-mer id, retained-read index) pair
_PAIR_DT = np.dtype([("k", "<i8"), ("r", "<i4")])
# k-mer hash partitions: every occurrence of a k-mer lands in the same
# partition file, so per-k-mer groups are complete partition-locally
STREAM_PARTS = 64
# cluster-member seq buckets on the gather pass
STREAM_BUCKETS = 64
# pair hash partitions: every emission of a pair lands in the same
# file, so per-partition np.unique gives exact global shared counts
PAIR_PARTS = 256
# Pair-ordinal chunk for vectorized edge emission: ~16 M pairs keeps
# the int64 transient arrays (t/gi/q/a_i/b_i/pair/parts/order) at
# ~1.4 GB per chunk -- the peak transient of the edge pass.
PAIR_CHUNK = 16 << 20


def _emit_to_parts(pair: np.ndarray, pfs) -> None:
    """Append canonical packed-pair u64s to pair-hash partition
    files. Partitions by high^low word so identical pairs always land
    in the same file."""
    parts = ((pair >> np.uint64(32)) ^ pair) % PAIR_PARTS
    order = np.argsort(parts, kind="stable")
    ps, pr = parts[order], pair[order]
    st = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    en = np.r_[st[1:], len(ps)]
    for s_, e_ in zip(st.tolist(), en.tolist()):
        pfs[int(ps[s_])].write(pr[s_:e_].tobytes())


def cluster_reads_streamed(inputs, reads2=None, workdir=None,
                           read_block=500_000,
                           mask_km=None, mask_min_contain=0.5, mask_k=21,
                           stats: dict | None = None,
                           n_partitions: int = STREAM_PARTS,
                           k: int = 21, min_shared: int = 2,
                           max_kmer_freq: float = 0.10,
                           max_cluster_reads: int = CLUSTER_MEMBER_CAP,
                           min_overlap: int = 30, assemble: bool = True,
                           verbose: bool = True) -> Iterator:
    """Shared-kmer clustering over streamed reads — same result as
    cluster_reads on the full input, but memory stays bounded at
    ~one read block + one k-mer partition + one pair partition.

    Pass 1 streams reads (masking per block) and appends each read's
    unique canonical k-mers as (kmer, read_idx) records to one of
    n_partitions disk files hashed by k-mer — same k-mer -> same
    partition, so k-mer groups are complete within a partition. Pass 2
    scans each k-mer partition and vectorized-emits all C(m,2)
    canonical read pairs of each passing group, appending each pair
    to one of PAIR_PARTS disk files hashed by the pair id — identical
    pairs always land in the same file, so per-partition np.unique
    yields exact global shared-kmer counts with only one pair
    partition resident in RAM. Union-find then runs in the canonical
    (-count, pair) order, identical to the in-memory path. Pass 3
    streams reads again: reads outside any multi-member cluster are
    yielded immediately as singletons; clustered members are bucketed
    by cluster id on disk, then assembled per bucket.

    RAM is bounded at ~one read block + one partition + one emission
    chunk + one pair partition + the qualified-edge arrays — no
    per-pair Python dict (v2/v3/v4 OOM'd on the RNA run when pair
    counts for deep coverage were materialized at full scale in RAM).
    Disk usage grows by ~8 B per pair emission, bounded by
    MAX_GROUP_MEMBERS per group; consumed k-mer partitions are
    deleted as they are read.

    Yields (member_ids, useqs, member_bp) tuples in a deterministic but
    different order than cluster_reads (singletons first, in read
    order, then assembled clusters bucket by bucket). stats receives
    n_raw, raw_bp, n_masked, masked_bp, n_reads, n_pairs, n_clusters.
    """
    if stats is None:
        stats = {}
    cleanup = workdir is None
    tmp = Path(workdir or tempfile.mkdtemp(prefix="omniphyl_clust_"))
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        # ---- pass 1: reads -> partitioned (kmer, rid) index on disk
        pfs = [open(tmp / f"kp{p}.bin", "wb")
               for p in range(n_partitions)]
        n_raw = raw_bp = n_masked = masked_bp = rid = 0
        t_pass = t0 = time.monotonic()
        for ids, seqs in _read_blocks(inputs, reads2, read_block):
            blk_bp = sum(len(s) for s in seqs)
            n_raw += len(ids)
            raw_bp += blk_bp
            if mask_km is not None:
                ids, seqs, dropped = _host_masked(
                    ids, seqs, mask_km, k=mask_k,
                    min_contain=mask_min_contain)
                n_masked += dropped
                masked_bp += blk_bp - sum(len(s) for s in seqs)
            for _name, s in zip(ids, seqs):
                kids = np.unique(_kmer_ids(s, k))
                if kids.size:
                    rec = np.empty(kids.size, dtype=_PAIR_DT)
                    rec["k"] = kids
                    rec["r"] = rid
                    for p, grp in groupby_parts(rec, n_partitions):
                        grp.tofile(pfs[p])
                rid += 1
                if verbose and rid % 2_000_000 == 0:
                    print(f"  cluster p1: {rid:,} reads "
                          f"({time.monotonic() - t_pass:.0f}s)",
                          flush=True)
        for f in pfs:
            f.close()
        stats.update(n_raw=n_raw, raw_bp=raw_bp, n_masked=n_masked,
                     masked_bp=masked_bp, n_reads=rid)
        if verbose:
            print(f"  cluster p1 done: {rid:,} reads in "
                  f"{time.monotonic() - t0:.0f}s", flush=True)
        if mask_km is not None and verbose:
            print(f"  host filter: dropped {n_masked:,} of {n_raw:,} "
                  "reads")
        n = rid

        # ---- pass 2: k-mer groups -> shared-kmer edge counts.
        # A per-pair dict is O(distinct pairs) in RAM -- hundreds of
        # millions of entries on deep metagenomes -> OOM (the v2-v4
        # kernels SIGKILL'd on the RNA run). Pairs are emitted once
        # and hash-partitioned to disk; counting is then exact and
        # partition-local.
        cap = max(MIN_FREQ_CAP, int(max_kmer_freq * n))
        stats["n_pairs"] = sum(
            (tmp / f"kp{p}.bin").stat().st_size // _PAIR_DT.itemsize
            for p in range(n_partitions)
            if (tmp / f"kp{p}.bin").exists())

        # gzip partition streams: pileup pair IDs repeat heavily, so
        # level-1 deflate bounds working-dir disk by a large factor
        pfs2 = [gzip.open(tmp / f"pp{p}.bin.gz", "wb",
                          compresslevel=1)
                for p in range(PAIR_PARTS)]
        n_emitted = 0
        t_pass = time.monotonic()
        for p in range(n_partitions):
            fp = tmp / f"kp{p}.bin"
            a = np.fromfile(fp, dtype=_PAIR_DT) if fp.exists() \
                else np.empty(0, dtype=_PAIR_DT)
            if not a.size:
                continue
            a.sort(order="k")
            ks, rs = a["k"], a["r"]
            starts = np.flatnonzero(
                np.r_[True, ks[1:] != ks[:-1]])
            ends = np.r_[starts[1:], len(ks)]
            m = ends - starts
            ent = _kmer_base_entropy_arr(ks[starts], k)
            sel = ((m >= 2) & (m <= cap)
                   & (m <= MAX_GROUP_MEMBERS)
                   & (ent >= KMER_MIN_ENTROPY))
            st_k = starts[sel]
            m_k = m[sel].astype(np.int64)
            del a, ks, starts, ends, m, ent, sel
            fp.unlink(missing_ok=True)     # partition consumed
            if not len(m_k):
                del rs
                continue
            # pair ordinal t -> (group, within-group triangle index
            # q) -> member indices (a_i, b_i): flat vectorized
            # all-pairs emission, no per-group loop
            pc = m_k * (m_k - 1) // 2
            off = np.zeros(len(pc) + 1, np.int64)
            np.cumsum(pc, out=off[1:])
            tot = int(off[-1])
            for c0 in range(0, tot, PAIR_CHUNK):
                t = np.arange(c0, min(c0 + PAIR_CHUNK, tot))
                gi = np.searchsorted(off[1:], t, side="right")
                q = t - off[gi]
                dm1 = 2 * m_k[gi] - 1
                a_i = ((dm1 - np.sqrt(dm1 * dm1 - 8 * q)) / 2
                       ).astype(np.int64)
                b_i = a_i + 1 + q - (a_i * (dm1 - a_i)) // 2
                base = st_k[gi]
                pa = rs[base + a_i].astype(np.uint64)
                pb = rs[base + b_i].astype(np.uint64)
                pair = (np.minimum(pa, pb) << 32) | np.maximum(pa, pb)
                _emit_to_parts(pair, pfs2)
            n_emitted += tot
            del rs
            if verbose and p % 16 == 0:
                print(f"  cluster p2: partition {p}/{n_partitions}, "
                      f"{n_emitted:,} pairs emitted "
                      f"({time.monotonic() - t_pass:.0f}s)",
                      flush=True)
        for f in pfs2:
            f.close()
        if verbose:
            print(f"  cluster p2 emit done: {n_emitted:,} pairs in "
                  f"{time.monotonic() - t_pass:.0f}s", flush=True)

        # exact edge counts, one pair partition resident at a time
        ep_l, ec_l = [], []
        t_pass = time.monotonic()
        for p in range(PAIR_PARTS):
            fp = tmp / f"pp{p}.bin.gz"
            buf = gzip.open(fp, "rb").read() if fp.exists() else b""
            arr = np.frombuffer(buf, dtype=np.uint64)
            if arr.size:
                u, c = np.unique(arr, return_counts=True)
                sel2 = c >= min_shared
                if sel2.any():
                    ep_l.append(u[sel2])
                    ec_l.append(c[sel2].astype(np.int64))
            fp.unlink(missing_ok=True)
            del arr
        if ep_l:
            ep = np.concatenate(ep_l)
            ec = np.concatenate(ec_l)
        else:
            ep = np.empty(0, np.uint64)
            ec = np.empty(0, np.int64)
        del ep_l, ec_l

        if verbose:
            print(f"  cluster p2: {len(ep):,} qualified edges "
                  f"(>= {min_shared} shared k-mers); union-find "
                  f"({time.monotonic() - t_pass:.0f}s)...", flush=True)

        # ---- union-find over ALL reads (identical to cluster_reads)
        t_pass = time.monotonic()
        parent = array("i", range(n))
        size = array("i", [1] * n)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        # canonical (-count, packed-pair) order: packed u64 ordering
        # is the same (i,j) lexicographic order as the tuple keys
        for e in ep[np.lexsort((ep, -ec))]:
            i, j = int(e >> 32), int(e & np.uint64(0xFFFFFFFF))
            ri_, rj_ = find(i), find(j)
            if ri_ == rj_ or size[ri_] + size[rj_] > max_cluster_reads:
                continue
            parent[rj_] = ri_
            size[ri_] += size[rj_]

        # rid -> cluster id for reads in multi-member clusters
        rid2cid = array("i", [-1] * n)
        cid_of = {}
        if ep.size:
            ends_ = np.unique(np.concatenate(
                [ep >> np.uint64(32), ep & np.uint64(0xFFFFFFFF)]))
            for i in ends_.tolist():
                r = find(i)
                if size[r] > 1:
                    if r not in cid_of:
                        cid_of[r] = len(cid_of)
                    rid2cid[i] = cid_of[r]
        del ep, ec
        stats["n_clusters"] = len(cid_of)
        if verbose:
            print(f"  cluster uf done: {len(cid_of):,} clusters in "
                  f"{time.monotonic() - t_pass:.0f}s", flush=True)

        # ---- pass 3: re-stream reads; singletons yield, members bucket
        bfs = [open(tmp / f"cb{b}.tsv", "w")
               for b in range(STREAM_BUCKETS)]
        rid = 0
        t_pass = time.monotonic()
        for ids, seqs in _read_blocks(inputs, reads2, read_block):
            if mask_km is not None:
                ids, seqs, _d = _host_masked(
                    ids, seqs, mask_km, k=mask_k,
                    min_contain=mask_min_contain)
            for name, s in zip(ids, seqs):
                c = rid2cid[rid]
                rid += 1
                if c < 0:
                    yield ([name], [s], len(s))
                else:
                    bfs[c % STREAM_BUCKETS].write(f"{c}\t{name}\t{s}\n")
            if verbose and rid % 4_000_000 == 0:
                print(f"  cluster p3: {rid:,} reads re-streamed "
                      f"({time.monotonic() - t_pass:.0f}s)",
                      flush=True)
        for f in bfs:
            f.close()
        if verbose:
            print(f"  cluster p3 stream done "
                  f"({time.monotonic() - t_pass:.0f}s); assembling "
                  "buckets...", flush=True)

        t_pass = time.monotonic()
        n_asm = 0
        for b in range(STREAM_BUCKETS):
            bp_ = tmp / f"cb{b}.tsv"
            if not bp_.exists() or not bp_.stat().st_size:
                continue
            by: dict[int, tuple[list, list]] = {}
            with open(bp_) as fh:
                for ln in fh:
                    cid_s, nm, sq = ln.rstrip("\n").split("\t", 2)
                    names, sqs = by.setdefault(int(cid_s), ([], []))
                    names.append(nm)
                    sqs.append(sq)
            for _cid, (nms, sqs) in by.items():
                if len(nms) > 1 and assemble:
                    useqs = assemble_cluster(_assembly_input(sqs),
                                             min_overlap=min_overlap)
                else:
                    useqs = list(sqs)
                yield (nms, useqs, sum(len(s) for s in sqs))
                n_asm += 1
            if verbose and (b + 1) % 16 == 0:
                print(f"  cluster p3: bucket {b + 1}/{STREAM_BUCKETS}, "
                      f"{n_asm:,} clusters assembled "
                      f"({time.monotonic() - t_pass:.0f}s)",
                      flush=True)
    finally:
        if cleanup:
            shutil.rmtree(tmp, ignore_errors=True)


def groupby_parts(rec: np.ndarray, n_parts: int) -> Iterator:
    """Yield (partition, sub-records) groups of a (kmer, rid) record
    array, partitioning on a mixed k-mer hash so common vs rare k-mers
    spread evenly across partitions."""
    parts = ((rec["k"] >> 16) ^ rec["k"]) % n_parts
    order = np.argsort(parts, kind="stable")
    ps, rs = parts[order], rec[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    ends = np.r_[starts[1:], len(ps)]
    for st, en in zip(starts.tolist(), ends.tolist()):
        yield int(ps[st]), rs[st:en]


def pack_fragments(seqs: list[str], max_chunk: int = MAX_INPUT,
                   sep: str = "NNNNN") -> list[str]:
    """'N'-join short unit seqs into <= max_chunk fragments, each seq
    kept intact (k-mer spectrum is additive across the N break)."""
    frags, cur = [], ""
    for s in seqs:
        piece = s[:max_chunk]
        cand = piece if not cur else cur + sep + piece
        if len(cand) > max_chunk:
            frags.append(cur)
            cur = piece
        else:
            cur = cand
    if cur:
        frags.append(cur)
    return frags


# ---------------------------------------------------- translation -----


def translate_frame(seq: str, frame: int) -> str:
    """In-frame peptide (standard code) for a 0-5 frame index.

    frames 0/1/2 = forward offsets; 3/4/5 = reverse-complement offsets
    (matches the model's active_frame head ordering). Codons containing
    non-ACGT bases -> 'X'; stop -> '*'."""
    if frame >= 3:
        seq = revcomp(seq)
        frame -= 3
    codes = BASE2DIGIT[np.frombuffer(seq.upper().encode("ascii",
                                                          "replace"),
                                     dtype=np.uint8)]
    aas = []
    for i in range(frame, len(codes) - 2, 3):
        c = codes[i:i + 3]
        if (c < 0).any():
            aas.append("X")
            continue
        aa = int(_AA_LUT[c[0] * 16 + c[1] * 4 + c[2]])
        aas.append("*" if aa == len(AA_LETTERS) else AA_LETTERS[aa])
    return "".join(aas)


# --------------------------------------------------------- run_profile ---


def _windows(seq: str, W: int, S: int) -> list:
    """Strided windows over a unit seq, tail-window included."""
    starts = ([0] if len(seq) <= W else
              list(range(0, len(seq) - W + 1, S)))
    if starts and starts[-1] + W < len(seq):
        starts.append(len(seq) - W)
    return [seq[a:a + W] for a in starts]


def _rows(arr, idxs):
    """Row-slice helper: None-safe array index, returns stacked rows."""
    if arr is None or not idxs:
        return None
    return arr[idxs]


def _host_sketch(host_fasta) -> set:
    """Union of canonical 21-mer ids over a host reference FASTA."""
    sk: set[int] = set()
    for _h, s, _c in iter_sequences(Path(host_fasta)):
        sk.update(_kmer_ids(s, 21).tolist())
    return sk


def _host_masked(ids, seqs, host_km: set, k: int = 21,
                 min_contain: float = 0.5) -> tuple:
    """Drop units whose k-mer containment in the host sketch exceeds
    min_contain — host reads dominate real metagenomic samples and
    would otherwise anchor the abundance profile on the host, not
    the community. Reads shorter than k (no k-mers) are kept."""
    keep_i = [i for i, s in enumerate(seqs)
              if _kmer_ids(s, k).size == 0
              or (len(set(_kmer_ids(s, k).tolist()) & host_km)
                  / len(set(_kmer_ids(s, k).tolist()))
                  <= min_contain)]
    return ([ids[i] for i in keep_i], [seqs[i] for i in keep_i],
            len(ids) - len(keep_i))


# ---------------------------------- shared unit-inference pipeline ----
# The primitives below are the inference core shared by `profile` and
# `screen`: resolve the input mode, build units (contigs / read clusters
# / raw reads, optionally host-masked), stream chunked predictions
# through per-unit pooled accumulators, and summarize per-unit function.


@dataclass
class UnitBuildStats:
    """Bookkeeping from input sequence loading, host filtering, and
    clustering."""
    mode: str                    # resolved: "contig" | "precontig" | "raw"
    n_raw_records: int           # input contigs or reads/pairs pre-mask
    raw_bp: int                  # total bases before host masking
    n_host_dropped: int          # contigs or reads dropped by host sketch
    host_dropped_bp: int         # bases dropped by host sketch
    n_units: int                 # emitted units
    n_windows: int               # total model windows across all units
    retained_reads: int          # sum(len(u["members"]) for u in units)
    retained_bp: int             # sum(u["bp"] for u in units)


@dataclass
class UnitInference:
    """Pooled Stage-1 predictions for a single completed unit."""
    unit_id: str
    members: list[str]
    seqs: list[str]              # assembled unitigs / packed frags / contig
    n_windows: int
    bp: int
    cov: float
    pooled_logp: dict            # rank -> float32 [1, C_r], log-softmaxed
    p_ood: dict                  # rank -> mean window p_ood in [0, 1]
    coding_prob: float           # mean window coding_frac in [0, 1]
    active_frame_mean: np.ndarray | None   # float32 [8] mean frame post.
    domains_mean: np.ndarray | None        # float32 [K] mean domain sigm.


def resolve_input_mode(inputs, mode: str = "auto") -> str:
    """Resolve "auto" to "contig" or "precontig" by scanning up to 200
    records of the first input (any sequence < 800 bp -> precontig)."""
    if mode != "auto":
        return mode
    mode = "contig"
    n_sample = 0
    for _i, s, _c in iter_sequences(Path(str(inputs[0]))):
        n_sample += 1
        if len(s) < 800:
            mode = "precontig"
        if n_sample >= 200:
            break
    return mode


def _read_blocks(inputs, reads2, block_size: int):
    """Yield (ids, seqs) blocks over read inputs, <= block_size
    records each. Keeps build_units' peak memory bounded on
    metagenome-scale inputs (the k-mer clustering index is
    all-in-memory at ~30 B/read-kmer; unbounded loads OOM'd a Kaggle
    VM at ~14M pairs). Each block is clustered independently, so
    clusters cannot span block boundaries -- a harmless approximation
    here because cluster membership is already capped at
    max_cluster_reads reads."""
    if reads2:
        it = iter_paired_sequences(Path(inputs[0]), Path(reads2))
    else:
        it = (rec for path in inputs
              for rec in iter_sequences(Path(path)))
    ids, seqs = [], []
    for rid, s, _c in it:
        ids.append(rid)
        seqs.append(s)
        if len(ids) >= block_size:
            yield ids, seqs
            ids, seqs = [], []
    if ids:
        yield ids, seqs


def build_units(inputs, mode: str = "auto", reads2=None,
                window: int = 500, stride: int = 250,
                cluster_k: int = 21, cluster_min_shared: int = 2,
                cluster_max_kmer_freq: float = 0.10,
                cluster_max_reads: int = CLUSTER_MEMBER_CAP,
                min_overlap: int = 30,
                pack_below: int = 300,
                pool_reads: bool = False,
                host_filter=None,
                host_min_contain: float = 0.5,
                extra_mask_kmers: set | None = None,
                read_block: int = 500_000,
                verbose: bool = True) -> tuple:
    """Load input sequences -> (units, UnitBuildStats).

    A unit is the pooled-evidence atom both `profile` and `screen`
    reason about: one assembly contig, one read cluster (with its
    assembled unitigs / packed virtual fragments), or one raw read.
    Each unit dict carries: id, members (input record ids), seqs,
    windows, virtual (window was 'N'-packed), cov, bp.
    """
    W, S = int(window), int(stride)
    mode = resolve_input_mode(inputs, mode)

    mask_km = None
    host_paths = []
    if host_filter is not None:
        host_paths = ([host_filter]
                      if isinstance(host_filter, (str, Path))
                      else list(host_filter))
    if host_paths or extra_mask_kmers:
        mask_km = set(extra_mask_kmers or set())
        for hp in host_paths:
            mask_km |= _host_sketch(hp)
        if verbose:
            print(f"  mask sketch: {len(mask_km):,} distinct kmers "
                  + (f"({len(host_paths)} host refs)" if host_paths
                     else "(extra mask only)"))

    units: list[dict] = []
    n_raw_records = raw_bp = 0
    n_host_dropped = host_dropped_bp = 0
    if mode == "contig":
        for path in inputs:
            for cid, seq, cov in iter_sequences(Path(path)):
                n_raw_records += 1
                raw_bp += len(seq)
                ws = [w for w in _windows(seq, W, S)
                      if sum(1 for b in w if b.upper() not in "ACGT")
                      <= 0.5 * len(w)]
                units.append({"id": cid, "members": [cid],
                              "seqs": [seq], "windows": ws,
                              "virtual": [False] * len(ws),
                              "cov": float(cov), "bp": len(seq)})
        if mask_km is not None:
            ids = [u["id"] for u in units]
            seqs = [u["seqs"][0] for u in units]
            ids_k, seqs_k, n_host_dropped = _host_masked(
                ids, seqs, mask_km, k=cluster_k,
                min_contain=host_min_contain)
            keep = set(ids_k)
            dropped_bp = sum(u["bp"] for u in units
                             if u["id"] not in keep)
            host_dropped_bp = dropped_bp
            units = [u for u in units if u["id"] in keep]
    elif mode == "precontig":
        gi = 0
        st = {}
        for members, useqs, member_bp in cluster_reads_streamed(
                inputs, reads2=reads2, read_block=read_block,
                mask_km=mask_km, mask_min_contain=host_min_contain,
                mask_k=cluster_k, stats=st,
                k=cluster_k, min_shared=cluster_min_shared,
                max_kmer_freq=cluster_max_kmer_freq,
                max_cluster_reads=cluster_max_reads,
                min_overlap=min_overlap, assemble=not pool_reads,
                verbose=verbose):
            if pool_reads:
                # cluster defines the pooling group only; each
                # member read is its own real model input
                frags = useqs
                virt = [False] * len(frags)
            else:
                # >= pack_below = real pre-contig windows; shorter
                # leftovers 'N'-packed into <=500 bp virtual frags
                big = [s for s in useqs if len(s) >= pack_below]
                frags = big + pack_fragments(
                    [s for s in useqs if len(s) < pack_below])
                virt = [False] * len(big) + \
                    [True] * (len(frags) - len(big))
            ws, wvirt = [], []
            for sq, v in zip(frags, virt):
                w = _windows(sq, W, S)
                ws += w
                wvirt += [v] * len(w)
            units.append({"id": f"pc_{gi}", "members": members,
                          "seqs": frags, "windows": ws,
                          "virtual": wvirt, "cov": 1.0,
                          "bp": member_bp})
            gi += 1
        n_raw_records = st["n_raw"]
        raw_bp = st["raw_bp"]
        n_host_dropped = st["n_masked"]
        host_dropped_bp = st["masked_bp"]
    elif mode == "raw":
        for ids, seqs in _read_blocks(inputs, reads2, read_block):
            blk_bp = sum(len(s) for s in seqs)
            n_raw_records += len(ids)
            raw_bp += blk_bp
            if mask_km is not None:
                ids, seqs, dropped = _host_masked(
                    ids, seqs, mask_km, k=cluster_k,
                    min_contain=host_min_contain)
                n_host_dropped += dropped
                host_dropped_bp += (blk_bp
                                    - sum(len(s) for s in seqs))
            for rid, s in zip(ids, seqs):
                units.append({"id": rid, "members": [rid],
                              "seqs": [s], "windows": [s[:W]],
                              "virtual": [False], "cov": 1.0,
                              "bp": len(s)})
        if mask_km is not None and verbose:
            print(f"  host filter: dropped {n_host_dropped:,} "
                  f"of {n_raw_records:,} reads")

    stats = UnitBuildStats(
        mode=mode, n_raw_records=n_raw_records, raw_bp=raw_bp,
        n_host_dropped=n_host_dropped,
        host_dropped_bp=host_dropped_bp,
        n_units=len(units),
        n_windows=sum(len(u["windows"]) for u in units),
        retained_reads=sum(len(u["members"]) for u in units),
        retained_bp=sum(u["bp"] for u in units))
    return units, stats


def _pool_chunk(pred: OmniPhylPredictor, slices, batch_size: int,
                pool_weighting: str = "uniform"):
    """Predict one slice chunk -> accumulate per-unit running sums.

    predict_sequences materializes every head output for every input
    row (the domains head alone is B x D floats), so holding one
    BatchPredictions across ALL windows OOMs at metagenome scale —
    observed SIGKILL on Kaggle. Only the pooled running sums are
    retained on u["acc"]. Windows are prior-free (apply_prior=False):
    pooled evidence is a product of experts on likelihoods, with the
    flat prior entering once at the unit level (I1 fix)."""
    seqs_r, seqs_v = [], []
    rows_map = []                            # per slice: (u, rr, rv)
    for u, off, take in slices:
        rr, rv = [], []
        for w, v in zip(u["windows"][off:off + take],
                        u["virtual"][off:off + take]):
            if v:
                rv.append(len(seqs_v))
                seqs_v.append(w)
            else:
                rr.append(len(seqs_r))
                seqs_r.append(w)
        rows_map.append((u, rr, rv))
    bp_r = (pred.predict_sequences(
        seqs_r, batch_size=batch_size, virtual_joined=False,
        apply_prior=False)
        if seqs_r else None)
    bp_v = (pred.predict_sequences(
        seqs_v, batch_size=batch_size, virtual_joined=True,
        apply_prior=False)
        if seqs_v else None)

    def rows(name, rr, rv, dict_key=None):
        parts = []
        for bp, idxs in ((bp_r, rr), (bp_v, rv)):
            if bp is None or not idxs:
                continue
            arr = getattr(bp, name)
            if arr is None:
                continue
            a = arr[dict_key] if dict_key is not None else arr
            parts.append(a[idxs])
        return np.concatenate(parts) if parts else None

    for u, rr, rv in rows_map:
        a = u.setdefault("acc", {
            "n": 0, "logp": {}, "w": {}, "pod": {},
            "cf": 0.0, "af": None, "dom": None})
        n_win = len(rr) + len(rv)
        a["n"] += n_win
        for t in pred.cls_targets:
            lpr = rows("logp", rr, rv, t)
            w = (entropy_window_weights(lpr)
                 if pool_weighting == "entropy"
                 else np.ones(len(lpr)))
            a["logp"][t] = a["logp"].get(t, 0.0) + \
                (lpr * w[:, None]).sum(0)
            a["w"][t] = a["w"].get(t, 0.0) + float(w.sum())
            a["pod"][t] = a["pod"].get(t, 0.0) + \
                float(rows("p_ood", rr, rv, t).sum())
        r = rows("coding_frac", rr, rv)
        if r is not None:
            a["cf"] += float(r.sum())
        r = rows("active_frame", rr, rv)
        if r is not None:
            a["af"] = r.sum(0) + (a["af"]
                                  if a["af"] is not None else 0)
        r = rows("domains", rr, rv)
        if r is not None:
            a["dom"] = r.sum(0) + (a["dom"]
                                   if a["dom"] is not None else 0)


def iter_unit_inferences(pred: OmniPhylPredictor, units: list,
                         batch_size: int = 256, pool_chunk: int = 0,
                         verbose: bool = True,
                         progress_label: str = "profile",
                         pool_weighting: str = "uniform"
                         ) -> Iterator[UnitInference]:
    """Stream chunked predictions and yield each unit's pooled
    UnitInference as soon as its windows complete.

    The old fixed POOL_CHUNK=20000 allocated [20000, C_species]
    float32 per chunk — 8 GB at ToL scale (C~100k) — and retained one
    [C_species] running-sum vector per unit until ALL chunks finished
    (~60 GB at 150k units). Here the chunk size scales down with the
    largest head so transient logp stays < ~1 GB, and each unit's
    accumulator is popped and freed the moment its windows are pooled.
    """
    if pool_chunk <= 0:
        max_c = max((len(pred.vocab.get(t, {})) + 1
                     for t in pred.cls_targets), default=1)
        # bound transient [pool_chunk, max_c] float32 below ~1 GB
        pool_chunk = min(20000, max(512, int(2.5e8 // max_c)))

    n_units = len(units)
    emit_idx = 0
    done_windows = 0

    def _emit_ready():
        nonlocal emit_idx
        while emit_idx < n_units:
            u = units[emit_idx]
            if not u["windows"]:
                emit_idx += 1                 # nothing to pool
                continue
            a = u.get("acc")
            if a is None or a["n"] < len(u["windows"]):
                break                         # slices still pending
            a = u.pop("acc")                  # free [C_species] sums
            # Arithmetic mean of (optionally entropy-weighted)
            # log-probabilities is an unnormalized log-geometric-mean
            # (mean(log p) <= log(mean p) by Jensen's); renormalize
            # over the known classes (cols 1..) so multi-window units
            # keep ~1 total probability mass.
            pooled = {}
            for t in pred.cls_targets:
                wt = max(a["w"].get(t, a["n"]), 1e-9)
                v = (a["logp"][t] / wt).copy()
                # flat prior enters ONCE per unit (user_flat_tau), not
                # M times per window (I1); tau=0 = prior-balanced
                lp0 = pred.flat_lp.get(t)
                if lp0 is not None and pred.user_flat_tau:
                    v = v + pred.user_flat_tau * lp0.numpy()
                v[0] = -1e9
                m = v.max()
                v = v - (m + np.log(np.exp(v - m).sum()))
                pooled[t] = v.reshape(1, -1)
            nn = max(a["n"], 1)
            emit_idx += 1
            yield UnitInference(
                unit_id=u["id"], members=list(u["members"]),
                seqs=list(u["seqs"]), n_windows=len(u["windows"]),
                bp=u["bp"], cov=u["cov"], pooled_logp=pooled,
                p_ood={t: float(a["pod"][t] / nn)
                       for t in pred.cls_targets},
                coding_prob=float(a["cf"] / nn),
                active_frame_mean=(
                    a["af"] / nn if a["af"] is not None else None),
                domains_mean=(
                    a["dom"] / nn if a["dom"] is not None else None))

    # slices: units in order, intra-unit slicing for units larger
    # than pool_chunk
    slices, nw = [], 0
    for u in units:
        off = 0
        while off < len(u["windows"]):
            take = min(pool_chunk - nw, len(u["windows"]) - off)
            slices.append((u, off, take))
            off += take
            nw += take
            if nw >= pool_chunk:
                _pool_chunk(pred, slices, batch_size, pool_weighting)
                done_windows += nw
                if verbose:
                    print(f"  {progress_label}: pooled "
                          f"{done_windows:,} windows", flush=True)
                slices, nw = [], 0
                yield from _emit_ready()
    if slices:
        _pool_chunk(pred, slices, batch_size, pool_weighting)
        done_windows += nw
    yield from _emit_ready()


def summarize_unit_function(ui: UnitInference, pred: OmniPhylPredictor,
                            domain_threshold: float = 0.5,
                            id2dom: dict | None = None) -> dict:
    """Per-unit functional summary: coding status, dominant frame,
    Pfam/InterPro domain ids, and an in-frame peptide when the unit
    is called coding."""
    if id2dom is None:
        id2dom = {i: d for d, i in pred.domain_vocab.items()}
    doms = []
    if pred.domain_vocab and ui.domains_mean is not None:
        mp = ui.domains_mean
        doms = [id2dom[i] for i in np.argsort(-mp)
                if mp[i] >= domain_threshold]
    coding_prob = ui.coding_prob
    status = ("coding" if coding_prob >= CODING_HI else
              "noncoding" if coding_prob < CODING_LO else "ambig")
    frame = (int(ui.active_frame_mean.argmax())
             if ui.active_frame_mean is not None else -1)
    longest = max(ui.seqs, key=len) if ui.seqs else ""
    pep = ""
    if status == "coding" and 0 <= frame < 6 and longest:
        pep = translate_frame(longest, frame)
    frame_lbl = (f"{'+' if frame < 3 else '-'}{frame % 3}"
                 if 0 <= frame < 6 else "none")
    return {"coding_status": status, "frame": frame_lbl,
            "domains": doms, "pep": pep}


def run_profile(model_path, inputs, out_prefix: Path,
                mode: str = "auto", reads2=None,
                window: int = 500, stride: int = 250,
                batch_size: int = 256, device: str = "auto",
                flat_prior_tau: float | None = None,
                conf_tau: float = 0.5, anc_tau: float = 0.2,
                pool_weighting: str = "uniform",
                cluster_k: int = 21, cluster_min_shared: int = 2,
                cluster_max_kmer_freq: float = 0.10,
                cluster_max_reads: int = CLUSTER_MEMBER_CAP,
                min_overlap: int = 30,
                pack_below: int = 300,
                domain_threshold: float = 0.5,
                pool_reads: bool = False,
                host_filter=None,
                host_min_contain: float = 0.5,
                read_block: int = 500_000,
                verbose: bool = True) -> dict:
    """Run profiling; writes precontig/taxonomy/function outputs;
    returns the summary dict."""
    out_prefix = Path(out_prefix)
    pred = OmniPhylPredictor(model_path, device=device,
                             flat_prior_tau=flat_prior_tau,
                             verbose=verbose)

    units, stats = build_units(
        inputs, mode=mode, reads2=reads2, window=window, stride=stride,
        cluster_k=cluster_k, cluster_min_shared=cluster_min_shared,
        cluster_max_kmer_freq=cluster_max_kmer_freq,
        cluster_max_reads=cluster_max_reads, min_overlap=min_overlap,
        pack_below=pack_below, pool_reads=pool_reads,
        host_filter=host_filter, host_min_contain=host_min_contain,
        read_block=read_block, verbose=verbose)
    mode = stats.mode

    if verbose:
        print(f"omniphyl profile [{mode}]: {stats.n_units} units, "
              f"{stats.n_windows:,} model inputs")

    # per-unit pooled calls (streamed: each unit's accumulator is
    # freed the moment its windows finish pooling)
    id2dom = {i: d for d, i in pred.domain_vocab.items()}
    tax_rows = []
    read_assign: dict[str, tuple] = {}
    total_reads = stats.retained_reads or 1
    total_bp = stats.retained_bp or 1
    for ui in iter_unit_inferences(pred, units, batch_size=batch_size,
                                   verbose=verbose,
                                   pool_weighting=pool_weighting):
        call = pred.call(
            ui.pooled_logp, conf_tau=conf_tau, anc_tau=anc_tau,
            p_ood={t: np.array([ui.p_ood[t]])
                   for t in pred.cls_targets})[0]
        fs = summarize_unit_function(ui, pred,
                                     domain_threshold=domain_threshold,
                                     id2dom=id2dom)
        tax_rows.append({
            "unit": ui.unit_id, "mode": mode,
            "n_members": len(ui.members), "n_windows": ui.n_windows,
            "length": max((len(s) for s in ui.seqs), default=0),
            "member_bp": ui.bp,
            "cov": ui.cov if mode == "contig" else "",
            "deepest_rank": call.deepest_rank or "unclassified",
            "lineage": call.lineage,
            "conf_at_deepest": (round(call.path_conf[call.deepest_rank],
                                      4) if call.deepest_rank else 0.0),
            "p_ood_domain": round(call.p_ood.get("domain", 0.0), 4),
            "coding_prob": round(ui.coding_prob, 4),
            "coding_status": fs["coding_status"], "frame": fs["frame"],
            "domains": ",".join(fs["domains"]), "pep": fs["pep"],
            "_seqs": ui.seqs,
        })
        for m in ui.members:
            read_assign[m] = (call.lineage, call.deepest_rank)

    # ---------------- abundance ------------------------------------------
    if mode == "contig":
        weights = {r["unit"]: r["member_bp"]
                   * max(r["cov"] or 1.0, 1e-9) for r in tax_rows}
    else:
        weights = {r["unit"]: float(r["n_members"]) for r in tax_rows}
    total_w = sum(weights.values()) or 1.0
    abund: dict[str, dict[str, float]] = {}
    for r in tax_rows:
        a = abund.setdefault(r["lineage"], {"weight": 0.0, "bp": 0.0,
                                            "n_units": 0})
        a["weight"] += weights[r["unit"]]
        a["bp"] += r["member_bp"]
        a["n_units"] += 1

    # ---------------- outputs ---------------------------------------------
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    cols = ("unit", "mode", "n_members", "n_windows", "length",
            "member_bp", "cov", "deepest_rank", "lineage",
            "conf_at_deepest", "p_ood_domain", "coding_prob",
            "coding_status", "frame", "domains")
    with open(str(out_prefix) + ".precontigs.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in tax_rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    with open(str(out_prefix) + ".precontigs.fasta", "w") as f:
        for r in tax_rows:
            for si, s in enumerate(r["_seqs"]):
                tag = r["unit"] if len(r["_seqs"]) == 1 \
                    else f"{r['unit']}.{si}"
                f.write(f">{tag} len={len(s)} reads={r['n_members']} "
                        f"taxon=\"{r['lineage']}\" "
                        f"conf={r['conf_at_deepest']} "
                        f"coding={r['coding_prob']} "
                        f"frame={r['frame']} domains={r['domains']}\n"
                        f"{s}\n")
    n_pep = 0
    with open(str(out_prefix) + ".precontigs.pep.fasta", "w") as f:
        for r in tax_rows:
            if r["pep"]:
                n_pep += 1
                f.write(f">{r['unit']} frame={r['frame']} "
                        f"taxon=\"{r['lineage']}\"\n{r['pep']}\n")
    unit_word = "bases" if mode == "contig" else "reads"
    with open(str(out_prefix) + ".taxonomic_profile.tsv", "w") as f:
        f.write(f"# sequence_abundance = fraction of {unit_word} "
                "(NOT cell/genome-copy abundance)\n")
        f.write("deepest_rank\tlineage\tabundance\tfrac_bp\tn_units\n")
        for lin, v in sorted(abund.items(),
                             key=lambda x: -x[1]["weight"]):
            rnk = next((r["deepest_rank"] for r in tax_rows
                        if r["lineage"] == lin), "unclassified")
            f.write(f"{rnk}\t{lin}\t{v['weight'] / total_w:.6f}\t"
                    f"{v['bp'] / total_bp:.6f}\t{v['n_units']}\n")
    # functional profile: domain hits normalized per Mb of coding seq
    coding_bp = sum(r["member_bp"] for r in tax_rows
                    if r["coding_status"] == "coding") or 1
    dcount = defaultdict(int)
    for r in tax_rows:
        for d in (r["domains"].split(",") if r["domains"] else []):
            dcount[d] += 1
    with open(str(out_prefix) + ".functional_profile.tsv", "w") as f:
        f.write("domain_id\tn_units\thits_per_mb_coding\n")
        for d, cnt in sorted(dcount.items(), key=lambda x: -x[1]):
            f.write(f"{d}\t{cnt}\t{1e6 * cnt / coding_bp:.1f}\n")
    if mode != "contig":
        with open(str(out_prefix) + ".reads.tsv", "w") as f:
            f.write("read_id\tdeepest_rank\tlineage\n")
            for rid in sorted(read_assign):
                lin, dr = read_assign[rid]
                f.write(f"{rid}\t{dr or 'unclassified'}\t{lin}\n")

    uncl = sum(weights[r["unit"]] for r in tax_rows
               if r["deepest_rank"] == "unclassified") / total_w
    n_coding = sum(1 for r in tax_rows
                   if r["coding_status"] == "coding")
    summary = {
        "mode": mode,
        "n_units": len(tax_rows),
        "host_filtered_units": (stats.n_host_dropped
                               if host_filter is not None else ""),
        "n_reads": (total_reads if mode != "contig" else ""),
        "n_lineages": len(abund),
        "unclassified_fraction": round(uncl, 4),
        "coding_units": n_coding,
        "coding_fraction_units": round(n_coding / max(len(tax_rows), 1),
                                       4),
        "peptides_emitted": n_pep,
        "abundance_basis": ("contig bases (cov-weighted when available)"
                            if mode == "contig" else "reads assigned"),
        "top_lineages": [
            {"lineage": lin, "abundance": round(v["weight"] / total_w, 6)}
            for lin, v in sorted(abund.items(),
                                 key=lambda x: -x[1]["weight"])[:10]],
    }
    (Path(str(out_prefix) + ".summary.json")).write_text(
        json.dumps(summary, indent=1))
    if verbose:
        print(f"omniphyl profile: wrote {out_prefix}.{{precontigs.tsv,"
              f"precontigs.fasta,precontigs.pep.fasta,"
              f"taxonomic_profile.tsv,functional_profile.tsv,"
              f"summary.json}}")
    return summary
