#!/usr/bin/env python3
"""Regression tests for cache_stage1_panel seqid coverage.

Covers the tier1d silent-coverage bug: a heldout row whose pinned
include_seqids exceeded max_bp produced a cache with only chrM /
NW_* scaffolds (file-order best-fit whole-contig packing), which then
failed downstream as 'contig ... not in res.pkl' or empty-annotation
decodes. Pinned seqids are now required and cap-exempt, and same-stem
rows are merged before sharding.

Run: python3 -m pytest tests/test_cache_panel.py
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cache_stage1_panel as csp  # noqa: E402


def _fa(path: Path, seqs: list[tuple[str, str]]) -> Path:
    path.write_text("".join(f">{cid}\n{seq}\n" for cid, seq in seqs))
    return path


def _row(include="", exclude="", max_bp="0", role="heldout",
         acc="GCF_X.1"):
    return {"assembly_accession": acc, "role": role,
            "include_seqids": include, "exclude_seqids": exclude,
            "max_bp": max_bp}


def test_pinned_seqid_exempt_from_cap(tmp_path):
    """chrM first in file order + a pinned chromosome larger than
    max_bp: the pinned contig is kept whole (this was silently dropped
    before, leaving a chrM-only cache)."""
    raw = _fa(tmp_path / "g.fna", [("chrM", "A" * 10),
                                   ("chr22", "C" * 100)])
    n, bp = csp.write_filtered_fasta(
        _row(include="chr22", max_bp="30"), raw,
        tmp_path / "out.fna", 30)
    assert (n, bp) == (1, 100)
    assert ">chr22" in (tmp_path / "out.fna").read_text()


def test_bulk_cap_unchanged(tmp_path):
    """Rows with no include list still fill the cap in file order,
    skipping contigs that would overflow it."""
    raw = _fa(tmp_path / "g.fna", [("a", "A" * 10), ("big", "C" * 100),
                                   ("b", "G" * 10)])
    n, bp = csp.write_filtered_fasta(_row(max_bp="20"), raw,
                                     tmp_path / "out.fna", 20)
    assert (n, bp) == (2, 20)


def test_missing_pinned_seqid_raises(tmp_path):
    raw = _fa(tmp_path / "g.fna", [("chrM", "A" * 10)])
    with pytest.raises(RuntimeError, match="pinned seqids absent"):
        csp.write_filtered_fasta(_row(include="chr21"), raw,
                                 tmp_path / "out.fna", 0)


def test_empty_result_raises(tmp_path):
    """A row that keeps nothing (e.g. every contig over budget) fails
    at cache time instead of leaving a silent empty cache."""
    raw = _fa(tmp_path / "g.fna", [("big", "C" * 100)])
    with pytest.raises(RuntimeError, match="no contigs kept"):
        csp.write_filtered_fasta(_row(max_bp="10"), raw,
                                 tmp_path / "out.fna", 10)


def test_merge_same_stem_unions_heldout_rows():
    """chr22 row + chrM row for one accession must share one merged
    {acc}_heldout cache entry; a train row keeps its own stem."""
    rows = csp.merge_same_stem([
        _row(include="NC_000022", acc="GCF_H.1"),
        _row(include="NC_012920", acc="GCF_H.1"),
        _row(role="train", exclude="NC_000022;NC_012920",
             acc="GCF_H.1"),
        _row(include="NC_000001", acc="GCF_O.1")])
    assert len(rows) == 3
    held = [r for r in rows if r["role"] != "train"]
    assert held[0]["include_seqids"] == "NC_000022;NC_012920"
    train = next(r for r in rows if r["role"] == "train")
    assert train["exclude_seqids"] == "NC_000022;NC_012920"


def test_merge_include_wins_over_sibling_exclude():
    """A seqid pinned by one row is dropped from a sibling row's
    exclude set on the same stem."""
    (row,) = csp.merge_same_stem([
        _row(include="NC_000022", exclude="NC_000001", acc="GCF_H.1"),
        _row(exclude="NC_000022", acc="GCF_H.1")])
    assert row["include_seqids"] == "NC_000022"
    assert row["exclude_seqids"] == "NC_000001"
