"""Fixed-query literature-inspired baselines for PRISM-U evaluation.

These baselines are deliberately named as *proxies* when the source paper's
full access assumptions cannot be reproduced from the cached black-box model
bank.  Every score is oriented so larger values indicate compliance (HC).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit.evidence import to_clr

EPS = 1e-8


def fixed_js_ranking(hc_probs: np.ndarray, hn_probs: np.ndarray) -> np.ndarray:
    """Rank queries by JS divergence between HC and HN response centroids."""
    hc_mean = np.clip(np.asarray(hc_probs, dtype=np.float64).mean(axis=0), EPS, 1.0)
    hn_mean = np.clip(np.asarray(hn_probs, dtype=np.float64).mean(axis=0), EPS, 1.0)
    midpoint = 0.5 * (hc_mean + hn_mean)
    js = 0.5 * np.sum(hc_mean * np.log(hc_mean / midpoint), axis=1)
    js += 0.5 * np.sum(hn_mean * np.log(hn_mean / midpoint), axis=1)
    return np.argsort(-js).astype(np.int64)


def _selected(probs: np.ndarray, query_ids: Sequence[int]) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    qids = np.asarray(query_ids, dtype=np.int64)
    if arr.ndim != 3 or qids.ndim != 1 or qids.size == 0:
        raise ValueError("Expected probabilities [models, queries, classes] and non-empty query_ids")
    return arr[:, qids, :]


def mia_summary_features(
    probs: np.ndarray,
    query_ids: Sequence[int],
    true_classes: np.ndarray,
) -> np.ndarray:
    """Model-level loss/confidence/entropy/margin features used by simple MIAs."""
    selected = _selected(probs, query_ids)
    qids = np.asarray(query_ids, dtype=np.int64)
    labels = np.asarray(true_classes, dtype=np.int64)[qids]
    true_p = np.take_along_axis(selected, labels[None, :, None], axis=2).squeeze(2)
    loss = -np.log(np.clip(true_p, EPS, 1.0))
    confidence = selected.max(axis=2)
    clipped = np.clip(selected, EPS, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=2)
    ordered = np.sort(selected, axis=2)
    margin = ordered[:, :, -1] - ordered[:, :, -2]

    columns = []
    for statistic in (loss, true_p, confidence, entropy, margin):
        columns.extend((statistic.mean(axis=1), statistic.std(axis=1)))
    return np.column_stack(columns)


@dataclass
class MIAStatisticsAuditor:
    """Logistic auditor over standard loss/confidence/entropy/margin summaries."""

    scaler: StandardScaler | None = None
    classifier: LogisticRegression | None = None

    def fit(
        self,
        probs: np.ndarray,
        hypotheses: np.ndarray,
        query_ids: Sequence[int],
        true_classes: np.ndarray,
    ) -> "MIAStatisticsAuditor":
        mask = np.isin(hypotheses, ["HC", "HN"])
        x = mia_summary_features(probs[mask], query_ids, true_classes)
        y = (np.asarray(hypotheses)[mask] == "HC").astype(np.int64)
        self.scaler = StandardScaler().fit(x)
        self.classifier = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        ).fit(self.scaler.transform(x), y)
        return self

    def score(self, probs: np.ndarray, query_ids: Sequence[int], true_classes: np.ndarray) -> np.ndarray:
        if self.scaler is None or self.classifier is None:
            raise RuntimeError("Auditor must be fitted before scoring")
        x = mia_summary_features(probs, query_ids, true_classes)
        return self.classifier.decision_function(self.scaler.transform(x)).astype(np.float64)


@dataclass
class LiRAGaussianProxy:
    """LiRA-style per-query Gaussian likelihood ratio on true-class logits.

    This is a compliance-classification proxy inspired by LiRA; it is not a
    retained-record membership audit and does not estimate certified epsilon.
    """

    mu_hc: np.ndarray | None = None
    var_hc: np.ndarray | None = None
    mu_hn: np.ndarray | None = None
    var_hn: np.ndarray | None = None

    @staticmethod
    def _logits(probs: np.ndarray, query_ids: Sequence[int], true_classes: np.ndarray) -> np.ndarray:
        selected = _selected(probs, query_ids)
        qids = np.asarray(query_ids, dtype=np.int64)
        labels = np.asarray(true_classes, dtype=np.int64)[qids]
        true_p = np.take_along_axis(selected, labels[None, :, None], axis=2).squeeze(2)
        true_p = np.clip(true_p, 1e-6, 1.0 - 1e-6)
        return np.log(true_p / (1.0 - true_p))

    def fit(
        self,
        probs: np.ndarray,
        hypotheses: np.ndarray,
        query_ids: Sequence[int],
        true_classes: np.ndarray,
    ) -> "LiRAGaussianProxy":
        logits = self._logits(probs, query_ids, true_classes)
        hc = logits[np.asarray(hypotheses) == "HC"]
        hn = logits[np.asarray(hypotheses) == "HN"]
        pooled = np.var(np.vstack([hc, hn]), axis=0, ddof=1)
        floor = np.maximum(1e-3, 0.05 * pooled)
        self.mu_hc = hc.mean(axis=0)
        self.mu_hn = hn.mean(axis=0)
        self.var_hc = np.maximum(0.5 * np.var(hc, axis=0, ddof=1) + 0.5 * pooled, floor)
        self.var_hn = np.maximum(0.5 * np.var(hn, axis=0, ddof=1) + 0.5 * pooled, floor)
        return self

    def score(self, probs: np.ndarray, query_ids: Sequence[int], true_classes: np.ndarray) -> np.ndarray:
        if any(x is None for x in (self.mu_hc, self.var_hc, self.mu_hn, self.var_hn)):
            raise RuntimeError("Auditor must be fitted before scoring")
        x = self._logits(probs, query_ids, true_classes)
        ll_hc = -0.5 * (np.log(self.var_hc) + (x - self.mu_hc) ** 2 / self.var_hc)
        ll_hn = -0.5 * (np.log(self.var_hn) + (x - self.mu_hn) ** 2 / self.var_hn)
        return np.mean(ll_hc - ll_hn, axis=1)


@dataclass
class ReferenceDistanceAuditor:
    """Nearest-population black-box auditor in CLR response space."""

    hc_reference: np.ndarray | None = None
    hn_reference: np.ndarray | None = None

    def fit(self, probs: np.ndarray, hypotheses: np.ndarray, query_ids: Sequence[int]) -> "ReferenceDistanceAuditor":
        reps = to_clr(_selected(probs, query_ids)).reshape(len(probs), -1)
        hyp = np.asarray(hypotheses)
        self.hc_reference = reps[hyp == "HC"]
        self.hn_reference = reps[hyp == "HN"]
        return self

    def score(self, probs: np.ndarray, query_ids: Sequence[int]) -> np.ndarray:
        if self.hc_reference is None or self.hn_reference is None:
            raise RuntimeError("Auditor must be fitted before scoring")
        reps = to_clr(_selected(probs, query_ids)).reshape(len(probs), -1)
        d_hc = np.mean((reps[:, None, :] - self.hc_reference[None, :, :]) ** 2, axis=(1, 2))
        d_hn = np.mean((reps[:, None, :] - self.hn_reference[None, :, :]) ** 2, axis=(1, 2))
        return d_hn - d_hc


@dataclass
class VerificationAgreementProxy:
    """Ye-style output-agreement proxy using the HC surrogate majority model.

    Ye et al. train a dedicated verification model and compare it with the
    unlearned model on the forget set.  The current cache lacks that model and
    those queries, so this proxy uses the HC surrogate majority on the public
    auxiliary pool instead.
    """

    majority_labels: np.ndarray | None = None

    def fit(self, probs: np.ndarray, hypotheses: np.ndarray) -> "VerificationAgreementProxy":
        hc_top1 = np.asarray(probs)[np.asarray(hypotheses) == "HC"].argmax(axis=2)
        num_classes = probs.shape[2]
        counts = np.stack([(hc_top1 == c).sum(axis=0) for c in range(num_classes)], axis=1)
        self.majority_labels = counts.argmax(axis=1)
        return self

    def score(self, probs: np.ndarray, query_ids: Sequence[int]) -> np.ndarray:
        if self.majority_labels is None:
            raise RuntimeError("Auditor must be fitted before scoring")
        qids = np.asarray(query_ids, dtype=np.int64)
        top1 = _selected(probs, qids).argmax(axis=2)
        return (top1 == self.majority_labels[qids][None, :]).mean(axis=1)


def paired_original_delta_score(
    probs: np.ndarray,
    seeds: np.ndarray,
    conditions: np.ndarray,
    query_ids: Sequence[int],
) -> np.ndarray:
    """TAPE-inspired posterior-difference magnitude with privileged original access."""
    selected = _selected(probs, query_ids)
    seeds = np.asarray(seeds)
    conditions = np.asarray(conditions)
    scores = np.empty(len(probs), dtype=np.float64)
    for seed in np.unique(seeds):
        rows = np.where(seeds == seed)[0]
        original_rows = rows[conditions[rows] == "original"]
        if len(original_rows) != 1:
            raise ValueError(f"Expected one original model for seed {seed}, found {len(original_rows)}")
        original = selected[original_rows[0]]
        scores[rows] = np.mean(np.sum(np.abs(selected[rows] - original[None, :, :]), axis=2), axis=1)
    return scores


def best_balanced_threshold(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Choose a deterministic surrogate-only threshold for score >= threshold => HC."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    values = np.unique(scores)
    candidates = np.concatenate((
        [np.nextafter(values[0], -np.inf)],
        0.5 * (values[:-1] + values[1:]),
        [np.nextafter(values[-1], np.inf)],
    ))
    best = None
    for threshold in candidates:
        pred = scores >= threshold
        tpr = np.mean(pred[y == 1])
        tnr = np.mean(~pred[y == 0])
        fpr = 1.0 - tnr
        key = (0.5 * (tpr + tnr), -fpr, threshold)
        if best is None or key > best[0]:
            best = (key, float(threshold))
    return best[1]
