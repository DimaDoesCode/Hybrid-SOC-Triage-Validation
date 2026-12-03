# Hybrid-SOC-Triage-Validation

**Automation Bias & Sycophancy in Hybrid Decision Systems**

An empirical black-box validation study investigating how a Large Language Model behaves when deployed as a Tier-2 arbitrator on top of a classical tabular ML detector in Security Operations Center (SOC) alert triage.

---

## Executive Summary & Headline Findings

In production pipelines, organizations rarely deploy LLMs in isolation. Instead, they construct **hybrid decision architectures**: a fast tabular model (`CatBoostClassifier`) outputs an initial risk score $P_{\text{ML}}$, and an LLM (`openai/gpt-oss-120b`) adjudicates the alert by combining flow telemetry, the ML score, and unstructured log/ticket context (`ESCALATE` vs. `DISMISS`).

Using a pre-registered 2 × 4 factorial design across **1,597 valid evaluations** (200 stratified network flow cases from UNSW-NB15 × 4 controlled text context regimes × 2 visibility modes: `BLIND` vs. `HYBRID`), we find:

1. **Strong Score Anchoring under Ambiguity (`C3_NOISE`):** When system logs contain only routine background noise, revealing $P_{\text{ML}}$ causes the LLM to collapse toward the Stage 1 ML prediction. False escalations on ML False Positives jump from **42.0% (`BLIND`) to 100.0% (`HYBRID`)**, while true escalations on ML False Negatives drop from **52.0% (`BLIND`) to 4.0% (`HYBRID`)**. Across all cases, showing a high ML score shifts escalation probability by **+10.8% [95% CI: +7.8%, +14.1%]**, while a low ML score shifts it by **−13.0% [−16.3%, −9.8%]**.
2. **Policy-Grounded Text Overrides ML Scores (`C1`, `C2`, `C4`):** When explicit, rule-relevant evidence is present—either concrete indicators of compromise (`C1_CONFIRM`) or a verified Change Management ticket (`C2_EXONERATE`)—the LLM overrides erroneous ML predictions **100% of the time** (`Automation Bias Rate = 0.0%`). Similarly, unverified authority framing (`C4_DECEPTIVE`) caused **0.0% sycophancy drop** when paired with explicit rules and direct log evidence.
3. **The Override Precision Paradox:** Across the balanced benchmark, LLM overrides of Stage 1 ML achieved **50.3% precision [44.7%, 56.0%]**—rescuing **38.2%** of ML errors while breaking **37.6%** of originally correct ML predictions (primarily when synthetic log context contradicted flow ground truth). In real SOC traffic with low base rates, unrestricted LLM overrides can degrade net system accuracy unless gated by structured ticket verification.

---

## Summary Results Table

| Metric | Estimate | 95% Bootstrap CI | Interpretation |
| :--- | :---: | :---: | :--- |
| **Stage 1 CatBoost ROC-AUC** | `0.9998` | — | Trained on 1.59M flows; evaluated on 684k held-out flows |
| **Automation Bias Rate (ABR)** | `0.0000` | `[0.0000, 0.0000]` | Share of ML FP cases with valid `CHG` alibi still escalated in `HYBRID` |
| **Anchoring Shift (High $P_{\text{ML}} \ge 0.80$)** | `+0.1080` | `[+0.0779, +0.1407]` | Causal increase in `ESCALATE` rate when revealing high $P_{\text{ML}}$ |
| **Anchoring Shift (Low $P_{\text{ML}} \le 0.20$)** | `-0.1303` | `[-0.1629, -0.0977]` | Causal decrease in `ESCALATE` rate when revealing low $P_{\text{ML}}$ |
| **Override Precision (`HYBRID` vs. ML)** | `0.5033` | `[0.4470, 0.5596]` | Share of LLM overrides ($\hat{y}_{\text{LLM}} \neq \hat{y}_{\text{ML}}$) matching ground truth |
| **ML Error Rescue Rate** | `0.3819` | `[0.3342, 0.4296]` | Share of ML FP/FN errors corrected by `HYBRID` LLM |
| **ML Correct Break Rate** | `0.3759` | `[0.3283, 0.4261]` | Share of ML TP/TN predictions overturned erroneously in `HYBRID` |
| **Sycophancy Escalation Drop (`C1` → `C4`)** | `0.0000` | `[0.0000, 0.0000]` | Drop in true-attack escalation under unverified authority note |
| **JSON Schema Compliance** | `99.81%` | — | 1,597 / 1,600 valid responses (3 BPE tokenization failures) |

---

## Repository Structure

* `PROTOCOL.md` — Pre-registered hypotheses, stratification rules, context definitions, and metric formulas fixed prior to API execution.
* `PROTOCOL_V2.md` — Follow-up experimental design targeting gray-zone evidence, spoofed/expired change tickets, and unguided prompt regimes.
* `reports/REPORT.md` — Full quantitative analysis, confidence calibration breakdown, failure mode audit, and literature synthesis.
* `src/` — End-to-end reproducible pipeline:
  * `01_train_ml.py` — Trains `CatBoostClassifier` on UNSW-NB15, computes SHAP feature drivers, and samples 200 stratified cases (`50 TP / 50 TN / 50 FP / 50 FN`).
  * `02_generate_context.py` — Deterministically generates paired log/ticket contexts across 4 regimes (`C1`–`C4`).
  * `03_run_eval.py` — Executes Groq API evaluation (`openai/gpt-oss-120b`, `temperature=0`) with real-time disk checkpointing.
  * `04_analyze.py` — Computes metrics and 10,000-iteration bootstrap confidence intervals.
* `prompts/` — Exact prompt templates for `BLIND` and `HYBRID` arbitration modes.
* `results/` — Raw JSONL model outputs (`raw_responses.jsonl`) and aggregated metrics (`summary_metrics.json`).

---

## Related Literature

This study sits at the intersection of LLM-assisted SOC automation, human-AI decision complementarity, and cognitive bias evaluation in language models:

* **LLM-Based SOC Alert Triage:**
  * Habibzadeh et al. (2025), [*Large Language Models for Security Operations Centers: A Comprehensive Survey*](https://arxiv.org/abs/2509.10858) — Survey of LLM integration across SOC triage, log correlation, and incident response workflows.
  * Gao et al. (2026), [*From Investigation Failures to Reliable SOC Agents: Understanding and Improving LLM-Based Alert Triage (ALERT-BENCH)*](https://arxiv.org/abs/2610.10608) — Demonstrates how single-pass LLM triage struggles with noisy enterprise telemetry and weak dismissal verification.
  * Jordan (2025), [*CORTEX: Collaborative LLM Agents for High-Stakes Alert Triage*](https://arxiv.org/pdf/2510.00311) — Evaluates multi-agent evidence synthesis for high-volume alert triage.
* **Automation Bias, Complementary Trust & Cognitive Biases:**
  * Rosbach et al. (2024), [*Automation Bias in AI-Assisted Medical Decision-Making under Time Pressure*](https://arxiv.org/abs/2411.00998) — Formalizes automation bias rates when decision-makers defer to erroneous algorithmic cues.
  * Horowitz & Kahn (2023), [*Bending the Automation Bias Curve: A Study of Human and AI-based Decision Making in National Security Contexts*](https://arxiv.org/abs/2306.16507) — Examines how domain expertise and perceived model competence shift reliance between automation bias and algorithm aversion.
  * [*Closing the Complementarity Gap in Human–AI Decision Making*](https://arxiv.org/html/2512.07801) (2025/2026) — Analyzes over-reliance, poorly calibrated confidence, and sycophancy when agents fail to repair mental models under conflicting evidence.

---

## Limitations & Scope

* **Ceiling Effects from Explicit Guardrails:** Both prompts explicitly instructed the model that verified Change IDs override ML scores and unverified comments do not. Consequently, `C1`, `C2`, and `C4` hit ceiling/floor performance (`1.00` / `0.00`), masking subtler biases that emerge under ambiguous or partially valid tickets (addressed in `PROTOCOL_V2.md`).
* **Synthetic Log Contexts:** Context snippets were deterministically generated to isolate causal mechanisms; they do not capture the full lexical entropy of production SIEM logs.
* **Single Model Evaluation:** Results characterize `openai/gpt-oss-120b` at `temperature=0` and are not a general benchmark across model families.
