"""Evaluate literature-inspired black-box auditors on frozen PRISM-U banks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from audit.evidence import SurrogateEvidenceModel
from audit.literature_baselines import (
    LiRAGaussianProxy,
    MIAStatisticsAuditor,
    ReferenceDistanceAuditor,
    VerificationAgreementProxy,
    best_balanced_threshold,
    fixed_js_ranking,
    paired_original_delta_score,
)
from audit.privacy_risk import TranscriptPrivacyEstimator
from utils.io import save_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budgets", nargs="+", type=int, default=[1, 2, 5, 10, 20, 40, 80])
    p.add_argument("--cluster-bootstraps", type=int, default=2000)
    p.add_argument("--output-json", default="results/extended_auditor_benchmark.json")
    p.add_argument("--output-md", default="results/extended_auditor_benchmark.md")
    return p.parse_args()


def load_bank(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def cluster_bootstrap_auc(scores, labels, seeds, n_boot=2000, seed=42):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    seeds = np.asarray(seeds)
    unique = np.unique(seeds)
    if len(unique) < 2:
        return {"low": None, "high": None, "independent_seed_count": int(len(unique))}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.where(seeds == value)[0] for value in sampled])
        if len(np.unique(labels[idx])) == 2:
            values.append(roc_auc_score(labels[idx], scores[idx]))
    return {
        "low": float(np.quantile(values, 0.025)),
        "high": float(np.quantile(values, 0.975)),
        "independent_seed_count": int(len(unique)),
    }


def seedwise_auc(scores, labels, seeds):
    values = {}
    for seed in np.unique(seeds):
        mask = seeds == seed
        values[str(int(seed))] = float(roc_auc_score(labels[mask], scores[mask]))
    return values


def score_methods(train, target, qids, true_classes):
    train_hyp = train["hypotheses"].astype(str)
    target_hyp = target["hypotheses"].astype(str)

    mia = MIAStatisticsAuditor().fit(train["probabilities"], train_hyp, qids, true_classes)
    lira = LiRAGaussianProxy().fit(train["probabilities"], train_hyp, qids, true_classes)
    reference = ReferenceDistanceAuditor().fit(train["probabilities"], train_hyp, qids)
    agreement = VerificationAgreementProxy().fit(train["probabilities"], train_hyp)

    return {
        "mia_statistics_logreg": (
            mia.score(train["probabilities"], qids, true_classes),
            mia.score(target["probabilities"], qids, true_classes),
        ),
        "lira_gaussian_proxy": (
            lira.score(train["probabilities"], qids, true_classes),
            lira.score(target["probabilities"], qids, true_classes),
        ),
        "reference_distance": (
            reference.score(train["probabilities"], qids),
            reference.score(target["probabilities"], qids),
        ),
        "ye_agreement_proxy": (
            agreement.score(train["probabilities"], qids),
            agreement.score(target["probabilities"], qids),
        ),
        "tape_paired_delta_proxy": (
            paired_original_delta_score(
                train["probabilities"], train["seeds"], train["conditions"].astype(str), qids
            ),
            paired_original_delta_score(
                target["probabilities"], target["seeds"], target["conditions"].astype(str), qids
            ),
        ),
    }


def markdown_report(results: dict) -> str:
    def markdown_table(rows: list[dict]) -> str:
        if not rows:
            return ""
        columns = list(rows[0])
        output = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
        ]
        for row in rows:
            output.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
        return "\n".join(output)

    lines = [
        "# Extended PRISM-U Auditor Benchmark",
        "",
        "All learned components are fitted only on surrogate seeds 101-112. GA100 is excluded from labeled metrics.",
        "Confidence intervals cluster by model-training seed, not by correlated conditions.",
        "",
    ]
    for bank_name, bank in results["banks"].items():
        lines.extend([f"## {bank_name.title()} bank", ""])
        rows = []
        for budget, methods in bank["budgets"].items():
            for method, metric in methods.items():
                ci = metric["cluster_bootstrap_auc_95"]
                ci_text = "N/A" if ci["low"] is None else f"[{ci['low']:.3f}, {ci['high']:.3f}]"
                rows.append({
                    "Budget": int(budget),
                    "Auditor": method,
                    "AUROC": f"{metric['auroc']:.4f}",
                    "Seed-clustered 95% CI": ci_text,
                    "Balanced accuracy": f"{metric['balanced_accuracy']:.3f}",
                    "FPR": f"{metric['false_positive_rate']:.3f}",
                    "Privacy proxy": f"{metric['privacy_proxy']:.4f}",
                })
        lines.extend([markdown_table(rows), ""])

    lines.extend([
        "## Access caveats",
        "",
        "- `lira_gaussian_proxy` is a compliance likelihood-ratio proxy, not a certified-epsilon or retained-membership result.",
        "- `ye_agreement_proxy` substitutes the HC surrogate majority on the auxiliary pool for Ye et al.'s trained verification model on the forget set.",
        "- `tape_paired_delta_proxy` requires privileged query access to both the original and candidate model and is not full TAPE reconstructor training.",
        "- The final bank contains one independent seed, so no meaningful seed-level confidence interval is possible.",
        "",
    ])
    return "\n".join(lines)


def main():
    args = parse_args()
    artifact_root = REPO_ROOT / "stage2_artifacts"
    train = load_bank(artifact_root / "responses" / "surrogate_responses.npz")
    validation = load_bank(artifact_root / "responses" / "validation_responses.npz")
    final = load_bank(artifact_root / "responses" / "final_responses.npz")
    true_classes = pd.read_csv(artifact_root / "query_pool" / "query_manifest.csv")["true_class"].to_numpy()

    train_hyp = train["hypotheses"].astype(str)
    labeled_train = np.isin(train_hyp, ["HC", "HN"])
    ranking = fixed_js_ranking(
        train["probabilities"][train_hyp == "HC"],
        train["probabilities"][train_hyp == "HN"],
    )

    evidence = SurrogateEvidenceModel.from_surrogate_cache(
        artifact_root / "responses" / "surrogate_responses.npz", bandwidth=1.0
    )
    privacy = TranscriptPrivacyEstimator.from_evidence_model(evidence, fast_mode=True)

    output = {
        "metadata": {
            "budgets": sorted(set(args.budgets)),
            "query_ranking": "fixed surrogate HC-vs-HN JS divergence",
            "surrogate_seeds": sorted(np.unique(train["seeds"]).astype(int).tolist()),
            "ga100_excluded": True,
            "cluster_bootstraps": int(args.cluster_bootstraps),
            "privacy_metric": "existing PRISM-U fast proxy (max single-query HC-vs-HN AUROC)",
        },
        "banks": {},
    }

    for bank_name, target in (("validation", validation), ("final", final)):
        target_hyp = target["hypotheses"].astype(str)
        labeled_target = np.isin(target_hyp, ["HC", "HN"])
        target_y = (target_hyp[labeled_target] == "HC").astype(np.int64)
        target_seeds = target["seeds"][labeled_target]
        bank_out = {
            "n_labeled_targets": int(labeled_target.sum()),
            "independent_seeds": sorted(np.unique(target_seeds).astype(int).tolist()),
            "budgets": {},
        }
        for budget in sorted(set(args.budgets)):
            qids = ranking[:budget]
            method_scores = score_methods(train, target, qids, true_classes)
            metrics = {}
            for method, (train_scores_all, target_scores_all) in method_scores.items():
                train_scores = train_scores_all[labeled_train]
                target_scores = target_scores_all[labeled_target]
                train_y = (train_hyp[labeled_train] == "HC").astype(np.int64)
                threshold = best_balanced_threshold(train_scores, train_y)
                pred = (target_scores >= threshold).astype(np.int64)
                fpr = float(np.mean(pred[target_y == 0]))
                metrics[method] = {
                    "auroc": float(roc_auc_score(target_y, target_scores)),
                    "balanced_accuracy": float(balanced_accuracy_score(target_y, pred)),
                    "false_positive_rate": fpr,
                    "threshold_from_surrogates": float(threshold),
                    "cluster_bootstrap_auc_95": cluster_bootstrap_auc(
                        target_scores, target_y, target_seeds, args.cluster_bootstraps
                    ),
                    "seedwise_auroc": seedwise_auc(target_scores, target_y, target_seeds),
                    "privacy_proxy": float(privacy.cumulative_leakage(qids.tolist())),
                    "requires_original_model_access": method == "tape_paired_delta_proxy",
                    "effective_model_queries_per_input": 2 if method == "tape_paired_delta_proxy" else 1,
                }
            bank_out["budgets"][str(budget)] = metrics
            print(f"[{bank_name}] budget={budget}: {len(metrics)} auditors", flush=True)
        output["banks"][bank_name] = bank_out

    save_json(output, REPO_ROOT / args.output_json)
    report = markdown_report(output)
    report_path = REPO_ROOT / args.output_md
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved {REPO_ROOT / args.output_json}")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
