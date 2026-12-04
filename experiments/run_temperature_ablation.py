"""Compare evidence and query-selection temperatures on the development bank."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from audit.audit_gain import AdaptivePosteriorGainEstimator
from audit.baseline_auditors import run_baseline_audit
from audit.evidence import SurrogateEvidenceModel
from audit.privacy_risk import TranscriptPrivacyEstimator
from audit.prism_u import PRISMUPolicy
from audit.stopping import SequentialStoppingEngine, StoppingConfig
from evaluation.metrics import compute_auroc, compute_decision_metrics
from models.black_box_target import load_cached_target_bank

BUDGETS = (5, 10, 20)
TEMPERATURES = {
    "unscaled": (1.0, 1.0),
    "current_mismatch": (5.38, 1.0),
    "consistent_scaling": (5.38, 5.38),
}
LOGGER = logging.getLogger(__name__)


class ReplayPolicy:
    """Replay the prefix of an already recorded, deterministic online audit."""

    def __init__(self, query_ids: list[int]) -> None:
        self.query_ids = query_ids

    def select_next(self, transcript) -> int:
        return self.query_ids[len(transcript)]


def labeled_targets(cache: Path, budget: int) -> dict:
    bank = load_cached_target_bank(cache, query_budget=budget)
    return {
        item["ground_truth"]["model_id"]: item
        for item in bank
        if item["ground_truth"]["hypothesis"] in ("HC", "HN")
    }


def run_arm(surrogate: Path, validation: Path, evidence_temperature: float, gain_temperature: float) -> dict:
    evidence = SurrogateEvidenceModel.from_surrogate_cache(surrogate, temperature=evidence_temperature)
    gain = AdaptivePosteriorGainEstimator(evidence, likelihood_temperature=gain_temperature)
    risk = TranscriptPrivacyEstimator.from_evidence_model(evidence, fast_mode=True)

    trajectories = {}
    targets_at_max_budget = labeled_targets(validation, max(BUDGETS))
    for index, (model_id, item) in enumerate(targets_at_max_budget.items(), start=1):
        target = item["target"]
        policy = PRISMUPolicy(target.pool_size, evidence, privacy_estimator=risk, gain_estimator=gain)
        result = run_baseline_audit(target=target, policy=policy, evidence_model=evidence)
        trajectories[model_id] = [step.query_id for step in result.steps]
        LOGGER.info("%s/%s trajectories recorded, latest %s", index, len(targets_at_max_budget), model_id)

    fixed = {}
    sequential = {}
    for budget in BUDGETS:
        for ood_mode, threshold in (("off", None), ("on", 1.05)):
            config = StoppingConfig(
                theta_pass=0.55, theta_fail=-0.55, query_budget=budget,
                ood_threshold=threshold, ood_min_steps=3,
            )
            engine = SequentialStoppingEngine(evidence_model=evidence, config=config)
            decisions = []
            for model_id, item in labeled_targets(validation, budget).items():
                target = item["target"]
                gt = item["ground_truth"]
                query_ids = trajectories[model_id]
                result = engine.run_audit(target=target, policy=ReplayPolicy(query_ids), privacy_estimator=risk)
                decisions.append({
                    **gt, "verdict": result.verdict, "reason": result.reason,
                    "queries": result.queries_used, "llr": result.final_llr,
                    "risk_proxy": result.cumulative_leakage,
                })
            labels = [int(row["hypothesis"] == "HC") for row in decisions]
            metrics = compute_decision_metrics([row["verdict"] for row in decisions], labels)
            if metrics["coverage"] == 0:
                metrics["conditional_accuracy"] = None
            sequential.setdefault(budget, {})[ood_mode] = {
                **metrics,
                "false_pass_count": sum(row["hypothesis"] == "HN" and row["verdict"] == "PASS" for row in decisions),
                "false_fail_count": sum(row["hypothesis"] == "HC" and row["verdict"] == "FAIL" for row in decisions),
                "mean_queries": float(np.mean([row["queries"] for row in decisions])),
                "mean_risk_proxy": float(np.mean([row["risk_proxy"] for row in decisions])),
                "stopping_reasons": dict(Counter(row["reason"] for row in decisions)),
                "targets": decisions,
            }
        targets = []
        for model_id, item in labeled_targets(validation, budget).items():
            target = item["target"]
            qids = trajectories[model_id][:budget]
            state = evidence.score_transcript(qids, target.query_batch(qids))
            targets.append({
                **item["ground_truth"], "llr": state.llr,
                "risk_proxy": risk.cumulative_leakage(qids), "query_ids": qids,
            })
        fixed[budget] = {
            "auroc": compute_auroc([row["llr"] for row in targets], [int(row["hypothesis"] == "HC") for row in targets]),
            "mean_risk_proxy": float(np.mean([row["risk_proxy"] for row in targets])),
            "targets": targets,
        }
    return {"bandwidth": evidence.bandwidth, "fixed": fixed, "sequential": sequential}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/temperature_ablation.json")
    parser.add_argument("--progress-log", type=Path)
    args = parser.parse_args()
    log_path = args.progress_log or args.output.with_name(f"{args.output.stem}_progress.log")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
    )
    response_dir = ROOT / "stage2_artifacts/responses"
    surrogate = response_dir / "surrogate_responses.npz"
    validation = response_dir / "validation_responses.npz"
    metadata = {
        "git_base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("audit/audit_gain.py", "audit/evidence.py", "audit/prism_u.py", "audit/stopping.py", "experiments/run_temperature_ablation.py")
        },
        "response_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (surrogate, validation)},
        "budgets": BUDGETS, "theta_pass": 0.55, "theta_fail": -0.55,
        "ood_threshold": 1.05, "ood_min_steps": 3,
        "privacy_proxy_budget": "unbounded", "per_step_risk_filter": False,
        "penalty_lambda": 1.0, "pre_filter_k": 50, "validation_seeds": [201, 202, 203, 204],
    }
    output = {"metadata": metadata, "status": "running", "arms": {}}
    LOGGER.info("Started evaluation of cached model responses")
    try:
        for name, (evidence_temperature, gain_temperature) in TEMPERATURES.items():
            LOGGER.info("Running %s", name)
            output["arms"][name] = {
                "evidence_temperature": evidence_temperature,
                "gain_temperature": gain_temperature,
                **run_arm(surrogate, validation, evidence_temperature, gain_temperature),
            }
            if len(output["arms"]) == len(TEMPERATURES):
                output["status"] = "complete"
            pending_output = args.output.with_suffix(args.output.suffix + ".tmp")
            pending_output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            pending_output.replace(args.output)
            LOGGER.info("Saved %s/%s configurations to %s", len(output["arms"]), len(TEMPERATURES), args.output)
    except Exception:
        LOGGER.exception("Evaluation failed")
        raise
    LOGGER.info("Evaluation complete")


if __name__ == "__main__":
    main()
