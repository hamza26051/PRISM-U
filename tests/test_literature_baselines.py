"""Tests for literature-inspired fixed-query auditing baselines."""
from __future__ import annotations

import numpy as np

from audit.literature_baselines import (
    LiRAGaussianProxy,
    MIAStatisticsAuditor,
    ReferenceDistanceAuditor,
    VerificationAgreementProxy,
    best_balanced_threshold,
    fixed_js_ranking,
    paired_original_delta_score,
)


def synthetic_bank():
    rng = np.random.default_rng(4)
    hypotheses = np.array(["HC", "HN", "HN", "HC", "HN", "HN"])
    conditions = np.array(["retrain", "original", "ga25"] * 2)
    seeds = np.array([1, 1, 1, 2, 2, 2])
    logits = rng.normal(size=(6, 12, 3))
    logits[hypotheses == "HC", :, 0] += 1.5
    exp = np.exp(logits - logits.max(axis=2, keepdims=True))
    probs = exp / exp.sum(axis=2, keepdims=True)
    return probs, hypotheses, conditions, seeds


def test_baselines_produce_finite_scores():
    probs, hypotheses, conditions, seeds = synthetic_bank()
    qids = fixed_js_ranking(probs[hypotheses == "HC"], probs[hypotheses == "HN"])[:5]
    true_classes = np.zeros(probs.shape[1], dtype=np.int64)

    auditors = [
        MIAStatisticsAuditor().fit(probs, hypotheses, qids, true_classes).score(probs, qids, true_classes),
        LiRAGaussianProxy().fit(probs, hypotheses, qids, true_classes).score(probs, qids, true_classes),
        ReferenceDistanceAuditor().fit(probs, hypotheses, qids).score(probs, qids),
        VerificationAgreementProxy().fit(probs, hypotheses).score(probs, qids),
        paired_original_delta_score(probs, seeds, conditions, qids),
    ]
    assert all(score.shape == (6,) and np.isfinite(score).all() for score in auditors)


def test_paired_delta_is_zero_for_original_models():
    probs, _hypotheses, conditions, seeds = synthetic_bank()
    scores = paired_original_delta_score(probs, seeds, conditions, [0, 1, 2])
    assert np.all(scores[conditions == "original"] == 0.0)


def test_balanced_threshold_separates_simple_scores():
    scores = np.array([3.0, 2.0, -1.0, -2.0])
    labels = np.array([1, 1, 0, 0])
    threshold = best_balanced_threshold(scores, labels)
    assert np.array_equal(scores >= threshold, labels.astype(bool))
