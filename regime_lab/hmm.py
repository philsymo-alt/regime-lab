"""Four-state Gaussian HMM with an auditable, causal forward filter.

Training (Baum-Welch) uses hmmlearn on the training window only. Inference uses our own
forward filter below, so every posterior can be traced: at bar t it uses observations up to t only.

    alpha_t(j) = b_j(o_t) * sum_i alpha_{t-1}(i) * a_ij
    P(state j | o_1..o_t) = alpha_t(j) / sum_k alpha_t(k)

Computed with per-step normalisation and log-space emissions to avoid underflow.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from regime_lab.config import HMM_FEATURES, HMM_ITER, HMM_SEED, N_REGIMES, REGIME_NAMES


@dataclass
class RegimeModel:
    startprob: np.ndarray      # (K,)
    transmat: np.ndarray       # (K, K) a_ij = P(next=j | now=i)
    means: np.ndarray          # (K, D)
    variances: np.ndarray      # (K, D) diagonal
    labels: list[str]          # regime name for each hidden state
    version: str = "hmm-v1"

    # ---- emissions
    def log_emission(self, X: np.ndarray) -> np.ndarray:
        """log b_j(o_t) for every t, j. X: (T, D) -> (T, K). Rows with NaN give 0 (no information)."""
        diff = X[:, None, :] - self.means[None, :, :]
        ll = -0.5 * (np.log(2 * np.pi * self.variances)[None] + diff ** 2 / self.variances[None]).sum(-1)
        ll[np.isnan(X).any(axis=1)] = 0.0
        return ll

    # ---- causal forward filter
    def filter(self, X: np.ndarray) -> np.ndarray:
        """Filtered posteriors (T, K). Row t depends only on X[:t+1]."""
        logb = self.log_emission(X)
        T, K = logb.shape
        out = np.empty((T, K))
        A = self.transmat
        prev = None
        for t in range(T):
            b = np.exp(logb[t] - logb[t].max())          # scaling: constant cancels in normalisation
            prior = self.startprob if prev is None else prev @ A
            a = b * prior
            s = a.sum()
            a = prior if s <= 0 or not np.isfinite(s) else a / s
            out[t] = a
            prev = a
        return out

    def filter_frame(self, X: np.ndarray, timestamps) -> pd.DataFrame:
        p = self.filter(X)
        # reorder columns into canonical regime order
        cols = {name: p[:, self.labels.index(name)] for name in REGIME_NAMES}
        df = pd.DataFrame(cols)
        df.insert(0, "timestamp", pd.Series(timestamps).reset_index(drop=True))
        return df

    def to_dict(self) -> dict:
        return {"startprob": self.startprob.tolist(), "transmat": self.transmat.tolist(),
                "means": self.means.tolist(), "variances": self.variances.tolist(),
                "labels": self.labels, "version": self.version, "features": HMM_FEATURES}

    @classmethod
    def from_dict(cls, d: dict) -> "RegimeModel":
        return cls(np.array(d["startprob"]), np.array(d["transmat"]), np.array(d["means"]),
                   np.array(d["variances"]), list(d["labels"]), d.get("version", "hmm-v1"))


def label_states(means: np.ndarray) -> tuple[list[str], list[str]]:
    """Name hidden states from their average (standardised) features. Returns labels and reasons.

    TREND_UP = highest average 8h trend, TREND_DOWN = lowest. Of the remaining two, the one with
    the more compressed volatility (lower vol_ratio) is SQUEEZE, the other CHOP.
    """
    ti, vi = HMM_FEATURES.index("trend_32"), HMM_FEATURES.index("vol_ratio")
    order = np.argsort(means[:, ti])
    labels = [""] * len(means)
    labels[order[-1]] = "TREND_UP"
    labels[order[0]] = "TREND_DOWN"
    rest = [i for i in range(len(means)) if not labels[i]]
    sq = min(rest, key=lambda i: means[i, vi])
    for i in rest:
        labels[i] = "SQUEEZE" if i == sq else "CHOP"
    reasons = []
    for i, name in enumerate(labels):
        m = dict(zip(HMM_FEATURES, np.round(means[i], 2)))
        reasons.append(f"state {i} -> {name}: avg trend {m['trend_32']:+.2f}, dist from EMA {m['ma_dist']:+.2f}, "
                       f"vol level {m['log_vol_16']:+.2f}, vol ratio {m['vol_ratio']:+.2f} (std units)")
    return labels, reasons


def fit(sequences: list[np.ndarray], n_iter: int = HMM_ITER, seed: int = HMM_SEED) -> tuple[RegimeModel, list[str], float]:
    """Fit on a list of standardised training sequences (one per asset). NaN rows are dropped
    (they only occur in the warm-up bars at the start of each sequence)."""
    from hmmlearn.hmm import GaussianHMM

    clean = [s[~np.isnan(s).any(axis=1)] for s in sequences]
    clean = [s for s in clean if len(s) > 100]
    X = np.vstack(clean)
    lengths = [len(s) for s in clean]
    hmm = GaussianHMM(n_components=N_REGIMES, covariance_type="diag", n_iter=n_iter,
                      random_state=seed, tol=1e-3, init_params="stmc", params="stmc")
    hmm.fit(X, lengths)
    variances = np.array([np.diag(c) for c in hmm.covars_])
    labels, reasons = label_states(hmm.means_)
    model = RegimeModel(hmm.startprob_, hmm.transmat_, hmm.means_, variances, labels)
    return model, reasons, float(hmm.score(X, lengths))
