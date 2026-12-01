# PRISM-U Independent Technical and Experimental Audit

Date: 2026-11-25  
Scope: repository, saved checkpoints and response banks, Stage-1 results, Stage-2 validation, existing PRISM-U evaluations, new conventional membership attacks, new literature-inspired auditor comparisons, and relevant primary research.

## Executive verdict

PRISM-U is a real, working research prototype with unusually good experiment plumbing. Its strongest demonstrated capability is **response-adaptive, auxiliary-pool-only auditing with a joint query/privacy budget and a PASS/FAIL/INCONCLUSIVE result**. At a five-query budget it reaches a useful point on its own measured accuracy/privacy frontier that the tested fixed auditors do not: validation AUROC 0.9375 at proxy leakage 0.5566, versus AUROC 1.0000 at proxy leakage 0.9323 for the strongest fixed methods.

That claim must be kept narrow. The privacy number is not conventional retained-record membership leakage and is not a privacy guarantee. It is a surrogate HC-vs-HN distinguishability score. At ten queries, full PRISM-U is not Pareto-optimal: the static privacy-aware baseline has higher AUROC and slightly lower proxy leakage. Sequential PRISM-U has high coverage but an unsafe false-FAIL rate on the small validation bank. The one-seed final bank is too easy to support a general conclusion.

The honest scientific status is therefore:

- **Engineering status:** solid research prototype; reproducible offline pipeline; all tests pass.
- **Evidence status:** promising proof of concept on one dataset, one architecture, one unlearning family, and four independent validation seeds.
- **Novel capability supported here:** the combination of response-adaptive acquisition, an explicit transcript-dependent risk score, hard budgets, and abstention.
- **Not yet supported:** certified unlearning, a retained-membership privacy guarantee, robustness to strategic providers, superiority over all existing auditors, or cross-dataset/method generality.

## What was independently verified

### Repository and artifact integrity

- Full automated suite: **64/64 tests passed**.
- Stage-2 gate artifacts report complete banks, disjoint seeds, valid probability tensors, and an auxiliary query pool disjoint from target training and validation data.
- Bank structure was checked directly:
  - surrogate: 72 models, seeds 101-112; 12 HC, 48 HN, 12 experimental;
  - validation: 24 models, seeds 201-204; 4 HC, 16 HN, 4 experimental;
  - final: 6 models, seed 42; 1 HC, 4 HN, 1 experimental.
- All **100 Stage-2 checkpoint files have distinct SHA-256 hashes**. The similarly sized files are not accidental copies.
- Three checkpoints were replayed from weights on six frozen auxiliary queries each. Saved and live probabilities agreed closely: maximum absolute differences were 0.0006071, 0.0003448, and 0.0000119; predicted classes were consistent. Small floating-point differences are expected across inference environments.
- Every saved probability row checked sums to one within `2.39e-7`.
- Minor provenance defect: two diagnostics JSON files still contain an old absolute cache path (`Desktop\New folder (2)`) even though the active artifacts resolve and validate from the current repository.

### Stage-1 model results

Accuracies were recomputed directly from the saved probability arrays, independently of the stored evaluation JSON.

| Model | Retain | Forget | Auxiliary | Validation | Official test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 99.275% | 99.275% | 92.920% | 92.680% | 92.720% |
| Exact retrain | 98.953% | 91.975% | 91.740% | 92.480% | 91.730% |

The retrained model's forget-set accuracy falls to approximately held-out accuracy, which is directionally correct. Accuracy by itself does not prove that individual forgotten records are no longer identifiable.

### Direct conventional membership-inference audit

Six black-box attacks were run on both Stage-1 models: loss, entropy, confidence, margin, logistic regression, and a two-hidden-layer MLP. Learned attacks trained on 5,000 retained members versus 5,000 validation nonmembers, then evaluated on a disjoint 5,000 retained members versus 5,000 official-test nonmembers. Confidence intervals use 2,000 stratified bootstrap replicates.

| Model | Strongest attack | AUROC | 95% bootstrap CI |
| --- | --- | ---: | ---: |
| Original | Logistic regression | 0.5417 | [0.5307, 0.5519] |
| Exact retrain | Logistic regression | 0.5533 | [0.5423, 0.5643] |

A same-source sensitivity run removed the possible validation-vs-official-test distribution confound by splitting 5,000 validation nonmembers into disjoint 2,500-record attack-training and evaluation halves. The strongest logistic attack remained above chance: original AUROC 0.5556 [0.5403, 0.5725], retrain AUROC 0.5482 [0.5323, 0.5649]. The ordering reverses, but the substantive conclusion does not: both models expose a modest membership signal.

Crucially, these values are **not comparable as the same quantity** to PRISM-U's reported transcript proxy. The direct attacks classify retained records; the PRISM-U proxy classifies HC versus HN surrogate behavior on auxiliary queries. The unstable ordering between original and retrain across the two legitimate MIA protocols further shows that the current proxy cannot be interpreted as ordinary retained-record membership protection.

## New auditor benchmark

All learned baselines were fitted only on surrogate seeds 101-112. Evaluation used the untouched validation seeds 201-204. GA100 remains excluded from binary HC/HN labels. Confidence intervals resample whole training seeds, avoiding the false independence of multiple conditions produced from the same seed.

The new implementations are:

- summary-statistic MIA logistic auditor: loss, true-class confidence, top-1 confidence, entropy, and margin;
- Gaussian likelihood-ratio compliance proxy inspired by LiRA-style auditing;
- nearest-reference distance auditor in centered-log-ratio response space;
- Ye-style agreement proxy using the HC surrogate majority as the verifier;
- paired original/candidate posterior-difference proxy inspired by TAPE.

These are compatible, controlled baselines. They are not falsely presented as full reproductions of papers whose access assumptions require canaries, repeated training, a dedicated verification model, backdoor insertion, or shadow-model reconstructors.

### Validation-bank headline comparison

| Budget | Method | AUROC | Balanced accuracy | FPR | PRISM privacy proxy |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5 | Full PRISM-U | 0.9375 | fixed-budget score only | n/a | 0.5566 |
| 5 | Fixed top-k | 1.0000 | score only | n/a | 0.9323 |
| 5 | MIA-statistics logistic | 0.9375 | 0.750 | 0.250 | 0.9323 |
| 5 | Gaussian LR proxy | 0.9844 | 0.875 | 0.250 | 0.9323 |
| 5 | Reference distance | 1.0000 | 1.000 | 0.000 | 0.9323 |
| 5 | Ye agreement proxy | 0.7812 | 0.625 | 0.250 | 0.9323 |
| 5 | TAPE paired-delta proxy | 1.0000 | 1.000 | 0.000 | 0.9323 |
| 10 | Full PRISM-U | 0.8438 | fixed-budget score only | n/a | 0.5594 |
| 10 | Static privacy-aware | 0.8750 | score only | n/a | 0.5556 |
| 10 | Fixed top-k/reference/TAPE proxy | 1.0000 | up to 1.000 | as low as 0.000 | 0.9323 |

Important interpretations:

1. At five queries, full PRISM-U is on the empirical accuracy/privacy frontier under its own proxy. It dominates random querying and matches the MIA-statistics AUROC with much lower proxy leakage.
2. The fixed reference and paired-delta proxies are more accurate, but use the single query already scored as maximally risky by PRISM-U's estimator. TAPE-style paired delta also requires access to both the original and candidate model, doubling model calls and changing the threat model.
3. At ten queries, full PRISM-U is dominated by the static privacy-aware baseline (0.8750 vs 0.8438 AUROC, with 0.5556 vs 0.5594 leakage). Adaptation is not automatically better.
4. Perfect AUROC does not imply a safe operating threshold. At budget ten, the MIA-statistics and Gaussian LR proxies both have AUROC 1.0 but balanced accuracy 0.875 and FPR 0.25 using thresholds transferred from surrogate training.
5. More queries can hurt a learned auditor under distribution shift. MIA-statistics AUROC varies from 1.0 at budget two to 0.75 at budget twenty and 0.8438 at budget eighty.

### Sequential behavior

At query budget ten on the validation bank:

| Policy | Coverage | Conditional accuracy | False-PASS | False-FAIL | AUROC | Mean queries | Proxy leakage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Privacy-blind active | 60% | 100% | 0% | 0% | 1.0000 | 7.5 | 0.9479 |
| Static privacy-aware | 5% | 100% | 0% | 0% | 0.8750 | 9.9 | 0.5556 |
| Full PRISM-U | 75% | 86.7% | 0% | 50% | 0.5000 | 7.8 | 0.5594 |

This is the clearest picture of both the promise and the problem. Full PRISM-U increases coverage from 5% to 75% at nearly the same proxy leakage as the static privacy-aware policy, and uses 14 distinct ten-query trajectories rather than one. But it incorrectly FAILs half of the compliant targets (2 of 4 HC cases). That is too unstable for deployment.

The source of this behavior is visible in code: `ThresholdCalibrator` exists and is imported, but the main comparison and sweep use fixed LLR boundaries ±2.944. The small, imbalanced validation bank does not justify interpreting those posterior thresholds as calibrated 95% probabilities.

### Final bank

The final bank has five labeled targets, all derived from one training seed. Nearly every auditor reaches AUROC 1.0 by two to five queries. No seed-clustered confidence interval is possible. This bank confirms that the code runs on seed 42; it does not establish generalization. It should not be the headline result.

## What PRISM-U can do that a normal fixed auditor cannot

The defensible distinction is architectural, not an absolute claim that no other method could ever be extended.

1. **Change the next query after seeing the current response.** Fixed MIA, reference-distance, LiRA-style fixed-query, and fixed top-k auditors commit to the same sequence for every target. PRISM-U generated 10 distinct five-query and 14 distinct ten-query trajectories on the validation bank.
2. **Optimize evidence and a transcript-dependent risk score together.** It can select a lower-ranked but lower-risk query after the transcript changes. A normal fixed auditor can use a static safe list, but it cannot react to the target's responses without being redesigned as an active policy.
3. **Enforce two hard resource limits online.** Query count and an explicit privacy-risk cap are checked before continuation, and the audit can stop INCONCLUSIVE rather than forcing a binary verdict.
4. **Operate through a strict black-box auxiliary pool.** The auditor does not receive weights, gradients, training records, or arbitrary input access. Several strong literature auditors require more access.
5. **Trade coverage for risk at runtime.** Under proxy budget 0.55 and query budget 10, PRISM-U reaches 75% coverage, 93.3% conditional accuracy, zero observed false-PASS, and leakage 0.5458. A conventional ranking score alone does not provide this tri-state operating behavior.

What it cannot currently claim:

- The privacy budget is not a differential-privacy epsilon, a retained-membership bound, or a compositional guarantee.
- Current evidence does not show resistance to an adaptive or deceptive provider.
- It does not reproduce the full certified-epsilon/canary, TAPE reconstructor, Athena backdoor, or Ye verification-model protocols.
- It has not been tested on SalUn, SCRUB, Fisher/NTK methods, language models, or datasets beyond CIFAR-10.
- The current binary labels treat exact retraining as the only compliant condition and original/GA25/GA50/GA75 as noncompliant. GA100 is experimental. This tests similarity to retraining under this bank, not a universal definition of unlearning compliance.

## Relationship to prior research

- [Tang, Joshi, and Kundu, *Characterizing Privacy-Audit Alignment in Behavioral Audit of Machine Unlearning*](https://arxiv.org/abs/2606.14518) studies a privacy/audit tradeoff with a fixed deterministic query sequence and explicitly leaves broader adaptive protocols open. PRISM-U's response-adaptive policy is meaningfully different, but its privacy estimator is much weaker than that paper's membership-audit construction.
- [Sarmasarkar, Koloskova, and Koyejo, *Auditing of Unlearning Algorithms*](https://arxiv.org/abs/2607.05898) uses repeated training/unlearning trials, canary inclusion, and LiRA-style likelihood ratios to lower-bound certified-unlearning epsilon. PRISM-U's saved bank cannot faithfully reproduce that protocol.
- [Ye et al., *Auditing Machine Unlearning: A Systematic Research on Whether Models Truly Forget*](https://arxiv.org/abs/2606.16110) trains a verification model and evaluates forget-set outputs. The benchmark's agreement method is only a controlled proxy because PRISM-U lacks that dedicated verifier and does not expose the forget set to the auditor.
- [Wang et al., *TAPE: Tailored Posterior Difference for Auditing of Machine Unlearning*](https://doi.org/10.1145/3696410.3714875) uses original/unlearned posterior differences plus influence-based shadows and reconstruction. The paired-delta result here tests the core signal, not full TAPE.
- [Sommer et al., *Athena: Probabilistic Verification of Machine Unlearning*](https://doi.org/10.56553/popets-2022-0072) needs a backdoor inserted before training. A post-hoc black-box response bank cannot reproduce it.
- [Zhang et al., *Verification of Machine Unlearning is Fragile*](https://proceedings.mlr.press/v235/zhang24bo.html) demonstrates that verification mechanisms can be circumvented by adversarial providers. PRISM-U has not yet been subjected to an equivalent strategic-provider test.
- [Guo et al., *Incentivizing Truthful Machine Unlearning via Hierarchical Auditing*](https://doi.org/10.24963/ijcai.2026/69) is a strategic hierarchical audit mechanism rather than a drop-in score. Its low-cost screening/high-precision escalation idea is complementary to PRISM-U.
- [Hartmann et al., *Audit Me If You Can: Query-Efficient Active Fairness Auditing of Black-Box LLMs*](https://arxiv.org/abs/2601.03087) supports the broader value of active query selection, but audits fairness rather than machine unlearning.
- [Gu, He, and Chen, *Auditing Approximate Machine Unlearning for Differentially Private Models*](https://doi.org/10.1109/icdm65498.2025.00134) has different assumptions centered on differentially private models; PRISM-U does not currently produce an equivalent DP guarantee.

## Highest-priority fixes and experiments

1. Replace the HC-vs-HN “privacy leakage” name with **surrogate transcript distinguishability** unless a genuine retained-membership experiment supports the privacy interpretation.
2. Calibrate sequential thresholds strictly out of sample, by seed, and report false-PASS/false-FAIL confidence intervals. Do not treat ±2.944 as empirical 95% confidence without calibration evidence.
3. Expand validation to at least tens of independent seeds and add a second dataset and architecture. Four seeds are insufficient for narrow confidence intervals or stable error-rate claims.
4. Add real unlearning families: SalUn, SCRUB, Fisher/NTK-style methods, and at least one data-free or fine-tuning method. Keep hyperparameter variants grouped by original training seed in all inference.
5. Run a faithful retained-membership privacy audit that varies inclusion of retained canaries across repeated train/unlearn runs. Then measure how an adaptive transcript changes attack advantage relative to no audit and fixed-query audits.
6. Add strategic-provider tests inspired by the fragility literature: output rounding, temperature manipulation, selective randomness, delayed behavior change, and a provider optimized to pass the audit while retaining forget-set information.
7. Report compute and access fairly. TAPE-like comparisons need two model calls per input and original-model access; backdoor/canary auditors need training-time cooperation; PRISM-U needs a large labeled surrogate bank.
8. Reserve a genuinely untouched multi-seed final test once calibration and model choices are frozen. Seed 42 was used in earlier Stage-1 development and one seed cannot support uncertainty estimates.

## Reproduction outputs

- `results/extended_auditor_benchmark.json` — machine-readable new auditor comparison.
- `results/extended_auditor_benchmark.md` — complete budget-by-budget tables.
- `results/direct_membership_audit.json` — six conventional MIA attacks on original and retrained Stage-1 models.
- `results/direct_membership_audit_same_distribution.json` — same-source MIA sensitivity control.
- `experiments/run_extended_auditor_benchmark.py` — benchmark runner.
- `experiments/run_direct_mia_audit.py` — direct membership runner.
- `audit/literature_baselines.py` — controlled auditor implementations.
- `tests/test_literature_baselines.py` — deterministic tests for new baselines.

Reproduction commands:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe experiments\run_extended_auditor_benchmark.py
.\.venv\Scripts\python.exe experiments\run_direct_mia_audit.py
.\.venv\Scripts\python.exe experiments\run_direct_mia_audit.py --protocol validation_split --sample-size 2500 --output results\direct_membership_audit_same_distribution.json
.\.venv\Scripts\python.exe -m pytest -q
```

## Bottom line

PRISM-U's best current contribution is not “more accurate than every normal auditor.” Strong fixed and privileged auditors are often more accurate on this bank. Its contribution is a **controllable online audit protocol** that can adapt queries, spend an explicit risk budget, stop early, and abstain. At five queries that produces a promising accuracy/risk tradeoff. The ten-query and sequential results show that the calibration and privacy interpretation are not mature enough for a strong scientific or deployment claim. The right next paper claim is “a promising adaptive auditing framework with preliminary CIFAR-10 evidence,” followed by the stronger multi-seed, multi-method, real-membership, and adversarial-provider experiments above.
