"""Run conventional membership-inference attacks on Stage-1 model outputs.

This experiment is intentionally separate from PRISM-U's transcript proxy.  It
asks the standard question: can an attacker distinguish retained training
records from held-out records using the model's black-box probabilities?

Learned attacks train and evaluate on disjoint member/nonmember samples.  The
default uses validation nonmembers for training and official-test nonmembers
for evaluation; ``validation_split`` provides a same-source sensitivity check.
Metric attacks use only the evaluation sample.  All sampling is deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from attacks.attack_evaluation import evaluate_all_attacks


def index_hash(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--bootstraps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument(
        "--protocol",
        choices=("official_test", "validation_split"),
        default="official_test",
        help=(
            "official_test trains nonmembers on validation and evaluates on the "
            "official test set; validation_split uses disjoint halves of validation "
            "to control for source-distribution shift"
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/direct_membership_audit.json")
    )
    return parser.parse_args()


def sample_rows(
    probs: np.ndarray, labels: np.ndarray, size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if size > len(probs):
        raise ValueError(f"Requested {size} rows from an array of length {len(probs)}")
    indices = rng.choice(len(probs), size=size, replace=False)
    return probs[indices], labels[indices], indices


def evaluate_model(path: Path, args: argparse.Namespace) -> dict:
    data = np.load(path, allow_pickle=False)
    rng = np.random.default_rng(args.seed)

    # Four mutually disjoint source partitions.  Within retain, the two member
    # samples are also disjoint by construction.
    retain_perm = rng.permutation(len(data["retain_probs"]))
    required = 2 * args.sample_size
    if required > len(retain_perm):
        raise ValueError(f"Need {required} retained rows, found {len(retain_perm)}")
    mem_train_idx = retain_perm[: args.sample_size]
    mem_eval_idx = retain_perm[args.sample_size : required]

    if args.protocol == "official_test":
        non_train_p, non_train_y, non_train_idx = sample_rows(
            data["validation_probs"], data["validation_labels"], args.sample_size, rng
        )
        non_eval_p, non_eval_y, non_eval_idx = sample_rows(
            data["test_probs"], data["test_labels"], args.sample_size, rng
        )
        non_train_source = "validation"
        non_eval_source = "official test"
    else:
        validation_perm = rng.permutation(len(data["validation_probs"]))
        if required > len(validation_perm):
            raise ValueError(
                f"validation_split needs {required} nonmembers; found {len(validation_perm)}"
            )
        non_train_idx = validation_perm[: args.sample_size]
        non_eval_idx = validation_perm[args.sample_size : required]
        non_train_p = data["validation_probs"][non_train_idx]
        non_train_y = data["validation_labels"][non_train_idx]
        non_eval_p = data["validation_probs"][non_eval_idx]
        non_eval_y = data["validation_labels"][non_eval_idx]
        non_train_source = "first disjoint validation sample"
        non_eval_source = "second disjoint validation sample"

    results = evaluate_all_attacks(
        member_probs_train=data["retain_probs"][mem_train_idx],
        nonmember_probs_train=non_train_p,
        member_probs_eval=data["retain_probs"][mem_eval_idx],
        nonmember_probs_eval=non_eval_p,
        member_labels_train=data["retain_labels"][mem_train_idx],
        nonmember_labels_train=non_train_y,
        member_labels_eval=data["retain_labels"][mem_eval_idx],
        nonmember_labels_eval=non_eval_y,
        n_boot=args.bootstraps,
        boot_seed=args.seed,
    )

    return {
        "model_file": str(path),
        "protocol": {
            "member_attack_train": "retain",
            "nonmember_attack_train": non_train_source,
            "member_attack_eval": "disjoint retain",
            "nonmember_attack_eval": non_eval_source,
            "protocol": args.protocol,
            "sample_size_per_class_per_partition": args.sample_size,
            "bootstrap_replicates": args.bootstraps,
            "seed": args.seed,
            "member_train_indices_sha256": index_hash(mem_train_idx),
            "member_eval_indices_sha256": index_hash(mem_eval_idx),
            "nonmember_train_indices_sha256": index_hash(non_train_idx),
            "nonmember_eval_indices_sha256": index_hash(non_eval_idx),
        },
        "attacks": [result.to_dict() for result in results],
        "max_auroc": max(result.auroc for result in results),
    }


def main() -> None:
    args = parse_args()
    model_paths = {
        "original": args.results_dir / "probs_original_seed42.npz",
        "retrain": args.results_dir / "probs_retrain_seed42.npz",
    }
    output = {
        "scope_warning": (
            "This is direct black-box membership inference on retained records. "
            "It is not PRISM-U's HC-vs-HN transcript proxy and does not estimate "
            "the privacy loss caused by a particular adaptive transcript."
        ),
        "models": {name: evaluate_model(path, args) for name, path in model_paths.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    for name, model in output["models"].items():
        print(name, "max AUROC", f"{model['max_auroc']:.4f}")
        for attack in model["attacks"]:
            print(
                " ", attack["attack_name"], f"{attack['auroc']:.4f}",
                f"[{attack.get('ci_low', float('nan')):.4f}, {attack.get('ci_high', float('nan')):.4f}]",
            )


if __name__ == "__main__":
    main()
