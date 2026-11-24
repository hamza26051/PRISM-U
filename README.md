# PRISM-U: Privacy-Budgeted Active Auditing for Machine Unlearning

**PRISM-U** is a black-box, privacy-aware, active auditing framework designed to verify machine unlearning compliance without exposing retained training data.

When an unlearned model is queried by an external auditor to verify whether designated forget data ($D_u$) was removed, query-response interactions inadvertently leak membership information regarding the retained training records ($D_r$). PRISM-U models compliance auditing, query budget allocation ($B_Q$), and retained-membership privacy risk expenditure ($B_P$) as a unified, transcript-adaptive sequential decision process terminating in $\text{PASS}$, $\text{FAIL}$, or $\text{INCONCLUSIVE}$ (abstention).

---

## Key Research Contributions

1. **Transcript-Dependent Marginal Privacy Risk ($\Delta L_t(x \mid \tau_t)$):** Vectorized empirical retained-set membership inference risk conditioned on the accumulated audit transcript $\tau_t$.
2. **Response-Adaptive Marginal Compliance Gain ($G_t(x \mid \tau_t)$):** Expected reduction in compliance hypothesis entropy evaluated over a surrogate reference bank.
3. **Budget-Aware Joint Acquisition:** Dual acquisition policies (Lagrangian additive and ratio) under a cumulative empirical privacy constraint:
   $$\text{Feasible}_t = \left\{ x \in Q \setminus \tau_t \;\middle|\; \hat{L}(\tau_t) + \max(0, \Delta L_t(x \mid \tau_t)) \le B_P \right\}$$
4. **Calibrated Sequential Stopping with Abstention:** Calibrated tri-state decision engine with temperature-scaled log-likelihood ratios (LLR) and explicit false-positive rate control ($\le 0.05$).

---

## Repository Structure

```text
├── configs/               # YAML experiment configurations (Stage 1, Stage 2, SalUn)
├── data/                  # Data loading, augmentations, and deterministic splits
├── models/                # ResNet-18 architecture, training, and black-box wrappers
├── unlearning/            # Unlearning algorithms (Gradient Ascent, SalUn saliency masking)
├── surrogates/            # Surrogate reference banks and response store serialization
├── audit/                 # Core PRISM-U engine, evidence models, acquisition policies, stopping rules
│   ├── acquisition.py     # Additive and ratio acquisition scorers
│   ├── audit_gain.py      # Static JS and adaptive posterior entropy gain estimators
│   ├── baseline_auditors.py# Audit runner driving black-box targets
│   ├── evidence.py        # Surrogate CLR evidence model and state updating
│   ├── fixed_policy.py    # Static JS top-K querying baseline
│   ├── privacy_risk.py    # Static risk R(x) and marginal risk Delta L_t estimators
│   ├── prism_u.py         # Full PRISM-U policy with feasibility filtering
│   ├── random_policy.py   # Uniform random querying baseline
│   ├── stopping.py        # Budget-aware sequential stopping engine (PASS/FAIL/INCONCLUSIVE)
│   └── transcript.py      # Immutable append-only audit transcript container
├── attacks/               # Independent retained-membership privacy evaluation suite
│   ├── attack_evaluation.py # MIA AUROC, Advantage, bootstrap CIs, transcript leakage
│   └── membership_inference.py # Loss, Entropy, Confidence, Margin, LogReg, MLP attacks
├── evaluation/            # Metrics, calibration, Pareto analysis, and publication plotting
│   ├── calibration.py     # Temperature and threshold calibrators
│   ├── compute_results.py # Markdown table generation for comparisons and ablations
│   ├── metrics.py         # AUROC, Brier score, bootstrap CIs, decision metrics
│   ├── pareto.py          # Pareto frontier extraction and hypervolume computation
│   └── plots.py           # Publication-grade plotting (Pareto, heatmaps, risk-coverage)
├── experiments/           # Benchmark runners, ablations, sweeps, and smoke tests
│   ├── run_ablations.py   # Component ablation suite (A1–A6)
│   ├── run_comparisons.py # 6-policy comparative evaluations across budget sweeps
│   ├── sweep_budgets.py   # 2D (B_P, B_Q) budget grid sweep runner
│   └── smoke_test.py      # CUDA environment pre-flight check
├── dashboard/             # Interactive Streamlit demonstration dashboard
│   └── app.py             # Dual-axis LLR and privacy trajectory visualizer
├── scripts/               # CLI orchestrators and plotting utilities
│   ├── build_bank.py      # 102-checkpoint reference bank trainer
│   ├── cache_responses.py # Auxiliary pool softmax prediction caching
│   ├── plot_budget_sweep.py # Feasibility phase diagram heatmap generator
│   └── validate_stage2.py # Pre-audit verification gate
├── tests/                 # 61 automated unit and integration tests
├── results/               # Experiment logs, summary tables, and publication figures
└── stage2_artifacts/      # Manifests, reports, and cached response arrays (.npz)
```

---

## Quick Start & Reproduction

### 1. Environment Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Test Suite
Verify that all 61 unit/integration tests pass and black-box AST isolation boundaries are preserved:
```bash
pytest -v
```

### 3. Run Comparative Baselines Benchmark
Evaluate all 6 standardized policies across query budgets $B_Q \in \{5, 10, 20\}$ on the held-out final test bank (Seed 42):
```bash
python experiments/run_comparisons.py --target-bank final --budgets 5 10 20 --output-json results/comparisons_final_seed42.json
python evaluation/compute_results.py --input-json results/comparisons_final_seed42.json --output-md results/comparisons_final_summary.md
```

### 4. Run 2D $(B_P, B_Q)$ Budget Sweep & Plot Phase Diagrams
```bash
python experiments/sweep_budgets.py --target-bank validation --output-json results/budget_sweep_matrix.json
python scripts/plot_budget_sweep.py
```

### 5. Run Component Ablation Suite (A1–A6)
```bash
python experiments/run_ablations.py --target-bank validation --output-json results/ablations_validation.json
python evaluation/compute_results.py --ablations-json results/ablations_validation.json --ablations-md results/ablations_summary.md
```

### 6. Launch Interactive Demonstration Dashboard
```bash
pip install streamlit
streamlit run dashboard/app.py
```

---

## Key Experimental Results

### Held-Out Final Target Bank (Seed 42)
*Evaluated on sealed test targets using frozen bandwidth $\sigma = 1.0$ and decision thresholds $\theta = \pm 2.944$:*

| Policy | Coverage ($\kappa$) | Inconclusive | False-PASS | Cond. Accuracy | Expected Queries $\mathbb{E}[T]$ | Mean Leakage ($\hat{L}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`privacy_blind_active`** | 100.0% | 0.0% | 0.0% | 100.0% | 8.2 | **0.9479** *(Severe Breach)* |
| **`static_privacy_aware`** | 0.0% | 100.0% | 0.0% | N/A | 20.0 (Maxed) | 0.6458 |
| **`full_prism_u`** | **100.0%** | **0.0%** | **0.0%** | **100.0%** | **12.2** | **0.5885** *(Controlled)* |

### Component Ablations (Validation Bank)
- **A1 (No Privacy Penalty):** Removing the privacy penalty spikes leakage to **0.9479** and causes a **25.0% false-PASS rate**.
- **A2 (No Early Stopping):** Forcing queries to maximum budget wastes **2.3$\times$ more queries** ($\mathbb{E}[T]=20.0$ vs $8.7$) without improving accuracy.
- **A3 (Static Risk):** Using static risk $R(x)$ instead of transcript-conditioned risk $\Delta L_t$ drops coverage by **10%** and requires **1.77$\times$ more queries** ($15.4$ vs $8.7$).
- **A6 (Ratio Acquisition):** Achieves the lowest leakage across all settings (**$\hat{L} = 0.5375$**) with **90.0% conditional accuracy in 8.2 queries**.

---

## Citation & Authors
- **Project:** PRISM-U: Privacy-Budgeted Active Auditing for Machine Unlearning
- **Authors:** Muhammad Abbas (23K-0068), Hamza Sheikh (23K-0060), Muhammad Sabeeh (23K-0002)
- **Institution:** FAST-NUCES, Karachi Campus (BS Artificial Intelligence)
