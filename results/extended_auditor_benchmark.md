# Extended PRISM-U Auditor Benchmark

All learned components are fitted only on surrogate seeds 101-112. GA100 is excluded from labeled metrics.
Confidence intervals cluster by model-training seed, not by correlated conditions.

## Validation bank

| Budget | Auditor | AUROC | Seed-clustered 95% CI | Balanced accuracy | FPR | Privacy proxy |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | mia_statistics_logreg | 0.6250 | [0.250, 1.000] | 0.750 | 0.250 | 0.9323 |
| 1 | lira_gaussian_proxy | 0.6250 | [0.250, 1.000] | 0.750 | 0.250 | 0.9323 |
| 1 | reference_distance | 0.6875 | [0.688, 1.000] | 0.500 | 0.250 | 0.9323 |
| 1 | ye_agreement_proxy | 0.5625 | [0.500, 0.688] | 0.500 | 0.000 | 0.9323 |
| 1 | tape_paired_delta_proxy | 0.9531 | [0.906, 1.000] | 0.906 | 0.188 | 0.9323 |
| 2 | mia_statistics_logreg | 1.0000 | [1.000, 1.000] | 0.875 | 0.250 | 0.9323 |
| 2 | lira_gaussian_proxy | 0.9375 | [0.812, 1.000] | 0.875 | 0.250 | 0.9323 |
| 2 | reference_distance | 0.9375 | [0.812, 1.000] | 0.750 | 0.250 | 0.9323 |
| 2 | ye_agreement_proxy | 0.8750 | [0.625, 1.000] | 0.875 | 0.250 | 0.9323 |
| 2 | tape_paired_delta_proxy | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 5 | mia_statistics_logreg | 0.9375 | [0.812, 1.000] | 0.750 | 0.250 | 0.9323 |
| 5 | lira_gaussian_proxy | 0.9844 | [0.953, 1.000] | 0.875 | 0.250 | 0.9323 |
| 5 | reference_distance | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 5 | ye_agreement_proxy | 0.7812 | [0.531, 1.000] | 0.625 | 0.250 | 0.9323 |
| 5 | tape_paired_delta_proxy | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 10 | mia_statistics_logreg | 1.0000 | [1.000, 1.000] | 0.875 | 0.250 | 0.9323 |
| 10 | lira_gaussian_proxy | 1.0000 | [1.000, 1.000] | 0.875 | 0.250 | 0.9323 |
| 10 | reference_distance | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 10 | ye_agreement_proxy | 0.7969 | [0.297, 1.000] | 0.750 | 0.250 | 0.9323 |
| 10 | tape_paired_delta_proxy | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 20 | mia_statistics_logreg | 0.7500 | [0.250, 1.000] | 0.875 | 0.250 | 0.9323 |
| 20 | lira_gaussian_proxy | 0.8750 | [0.438, 1.000] | 0.875 | 0.250 | 0.9323 |
| 20 | reference_distance | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 20 | ye_agreement_proxy | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 20 | tape_paired_delta_proxy | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 40 | mia_statistics_logreg | 0.8750 | [0.750, 1.000] | 0.625 | 0.500 | 0.9323 |
| 40 | lira_gaussian_proxy | 1.0000 | [1.000, 1.000] | 0.875 | 0.250 | 0.9323 |
| 40 | reference_distance | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 40 | ye_agreement_proxy | 0.9375 | [0.812, 1.000] | 0.750 | 0.250 | 0.9323 |
| 40 | tape_paired_delta_proxy | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 80 | mia_statistics_logreg | 0.8438 | [0.719, 1.000] | 0.750 | 0.250 | 0.9323 |
| 80 | lira_gaussian_proxy | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 80 | reference_distance | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |
| 80 | ye_agreement_proxy | 1.0000 | [1.000, 1.000] | 0.906 | 0.188 | 0.9323 |
| 80 | tape_paired_delta_proxy | 1.0000 | [1.000, 1.000] | 1.000 | 0.000 | 0.9323 |

## Final bank

| Budget | Auditor | AUROC | Seed-clustered 95% CI | Balanced accuracy | FPR | Privacy proxy |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | mia_statistics_logreg | 1.0000 | N/A | 0.500 | 0.000 | 0.9323 |
| 1 | lira_gaussian_proxy | 1.0000 | N/A | 0.500 | 0.000 | 0.9323 |
| 1 | reference_distance | 1.0000 | N/A | 0.500 | 0.000 | 0.9323 |
| 1 | ye_agreement_proxy | 0.5000 | N/A | 0.500 | 0.000 | 0.9323 |
| 1 | tape_paired_delta_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 2 | mia_statistics_logreg | 1.0000 | N/A | 0.500 | 0.000 | 0.9323 |
| 2 | lira_gaussian_proxy | 1.0000 | N/A | 0.500 | 0.000 | 0.9323 |
| 2 | reference_distance | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 2 | ye_agreement_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 2 | tape_paired_delta_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 5 | mia_statistics_logreg | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 5 | lira_gaussian_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 5 | reference_distance | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 5 | ye_agreement_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 5 | tape_paired_delta_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 10 | mia_statistics_logreg | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 10 | lira_gaussian_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 10 | reference_distance | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 10 | ye_agreement_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 10 | tape_paired_delta_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 20 | mia_statistics_logreg | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 20 | lira_gaussian_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 20 | reference_distance | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 20 | ye_agreement_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 20 | tape_paired_delta_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 40 | mia_statistics_logreg | 1.0000 | N/A | 0.500 | 0.000 | 0.9323 |
| 40 | lira_gaussian_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 40 | reference_distance | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 40 | ye_agreement_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 40 | tape_paired_delta_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 80 | mia_statistics_logreg | 0.7500 | N/A | 0.500 | 0.000 | 0.9323 |
| 80 | lira_gaussian_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 80 | reference_distance | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 80 | ye_agreement_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |
| 80 | tape_paired_delta_proxy | 1.0000 | N/A | 1.000 | 0.000 | 0.9323 |

## Access caveats

- `lira_gaussian_proxy` is a compliance likelihood-ratio proxy, not a certified-epsilon or retained-membership result.
- `ye_agreement_proxy` substitutes the HC surrogate majority on the auxiliary pool for Ye et al.'s trained verification model on the forget set.
- `tape_paired_delta_proxy` requires privileged query access to both the original and candidate model and is not full TAPE reconstructor training.
- The final bank contains one independent seed, so no meaningful seed-level confidence interval is possible.
