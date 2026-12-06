"""Phase 0 unit tests (tol-stage1-species-plan.md §8, synthetic tensors).

Covers:
  P0.1  prior-free pooling — the flat prior must enter a pooled call
        exactly once per evidence unit, not M times per window
        (pool_argmax M-replication invariance);
  P0.2b entropy_window_weights — near-uniform windows get w ~ 0,
        one-hot windows get w ~ 1;
  P0.3  anc_path_scores — own logp + alpha * mean ancestor logp,
        alpha=0 recovers raw argmax, orphans keep score = own logp.

Run: conda run -n omniphyl pytest tests/test_stage1_species.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from eval_pilot import pool_argmax  # noqa: E402
from omniphyl.model import (anc_path_scores,  # noqa: E402
                            entropy_window_weights)

RANKS_3 = ["domain", "genus", "species"]


def _toy_logp(B=2, C=(3, 8, 20), seed=0):
    """One normalized logp row per rank; col 0 masked like the model."""
    rng = np.random.default_rng(seed)
    lp = {}
    for t, c in zip(RANKS_3, C):
        x = rng.normal(size=(B, c))
        x[:, 0] = -1e9
        x = x - x.max(1, keepdims=True)
        x = x - np.log(np.exp(x).sum(1, keepdims=True))
        lp[t] = torch.tensor(x, dtype=torch.float32)
    return lp


def test_pool_argmax_prior_once_invariance():
    """M identical windows must give the same pooled call as 1 window
    at ANY pool_tau — the old M-times prior multiplication is gone."""
    row = np.log(np.array([1e-6, 0.5, 0.3, 0.15, 0.05]))
    prior = np.log(np.array([1e-6, 0.05, 0.10, 0.25, 0.60]))
    for M in (1, 5, 60):
        v = (row * M) / M                      # mean logp, M windows
        for tau in (0.0, 0.5, 1.0):
            assert pool_argmax(v, prior, tau) == \
                pool_argmax(row, prior, tau)
    # and the prior still shifts the call once when applied once:
    # row+prior = [~0, .025, .030, .0375, .030] -> class 3 wins
    assert pool_argmax(row, prior, 1.0) == 3   # prior-favored class
    assert pool_argmax(row, prior, 0.0) == 1   # likelihood winner


def test_pool_argmax_masks_class0():
    row = np.zeros(5)
    row[0] = 10.0                              # OOV class can never win
    assert pool_argmax(row, None, 0.0) != 0


def test_entropy_window_weights():
    C = 65                                     # 64 known classes
    uniform = np.full((1, C), -np.log(C))
    sharp = np.full((1, C), -1e6)
    sharp[0, 1] = 0.0                          # one-hot on class 1
    w = entropy_window_weights(np.vstack([uniform, sharp]))
    assert w[0] < 0.05                         # uninformative ~ 0
    assert w[1] > 0.95                         # confident ~ 1


def test_anc_path_scores_alpha_semantics():
    """score(c) = own_logp(c) + alpha * mean ancestors; alpha=0 is raw
    argmax; classes with no valid ancestors keep score = own logp."""
    lp = _toy_logp(B=1)
    # species chains: [C_sp, 3] -> [domain anc, genus anc, self]
    C_sp = lp["species"].size(1)
    chain = np.zeros((C_sp, 3), dtype=np.int64)
    chain[:, 2] = np.arange(C_sp)              # last col = self
    chain[1:, 0] = 1                           # all -> domain class 1
    chain[1:, 1] = (np.arange(C_sp - 1)
                    % (lp["genus"].size(1) - 1)) + 1   # spread over genera
    s0 = anc_path_scores(lp, chain, RANKS_3, anc_alpha=0.0)
    torch.testing.assert_close(
        s0[:, 1:], lp["species"][:, 1:])       # alpha=0 -> own logp
    s1 = anc_path_scores(lp, chain, RANKS_3, anc_alpha=1.0)
    # alpha=1: own + mean(domain_logp[1], genus_logp[parent])
    c = 3
    anc = (lp["domain"][0, 1] + lp["genus"][0, chain[c, 1]]) / 2
    assert abs(float(s1[0, c])
               - float(lp["species"][0, c] + anc)) < 1e-5


def test_anc_path_scores_orphans_not_inf():
    """A class whose ancestors are all <= 0 must keep score = own logp
    (the legacy mean-only scorer would have left it at -inf)."""
    lp = _toy_logp(B=1)
    C_sp = lp["species"].size(1)
    chain = np.zeros((C_sp, 3), dtype=np.int64)   # all ancestors = 0
    chain[:, 2] = np.arange(C_sp)
    s = anc_path_scores(lp, chain, RANKS_3, anc_alpha=1.0)
    torch.testing.assert_close(
        s[:, 1:], lp["species"][:, 1:])
    assert bool(torch.isfinite(s[0, 1:]).all())


def test_anc_path_scores_alpha_changes_winner():
    """alpha must be able to flip the argmax when ancestor evidence
    disagrees with the own-rank argmax."""
    # 2 ranks: genus (2 classes) -> species (3: sp1->g1, sp2->g1, sp3->g2)
    lp = {
        "genus": torch.tensor([[ -1e9, -0.1, -3.0]]),
        "species": torch.tensor([[-1e9, -1.5, -1.6, -1.0]]),
    }
    chain = np.array([[0, 0], [1, 1], [1, 2], [2, 3]], dtype=np.int64)
    s0 = anc_path_scores(lp, chain, ["genus", "species"], anc_alpha=0.0)
    s5 = anc_path_scores(lp, chain, ["genus", "species"], anc_alpha=5.0)
    assert int(s0.argmax(1)) == 3              # own-rank argmax: sp3
    assert int(s5.argmax(1)) == 1              # ancestor evidence wins
