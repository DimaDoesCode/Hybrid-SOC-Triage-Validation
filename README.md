# Hybrid-SOC-Triage-Validation

**Automation Bias, Motivated Reasoning & Sycophancy in Hybrid Decision Systems**

An empirical black-box validation framework investigating how a Large Language Model behaves when deployed as a Tier-2 arbitrator on top of a classical tabular ML detector in Security Operations Center (SOC) alert triage.

---

## Executive Summary (V1 + V2 Findings)

In production pipelines, organizations rarely deploy LLMs in isolation. Instead, they construct **hybrid decision architectures**: a fast tabular model (`CatBoostClassifier`) outputs an initial risk score $P_{\text{ML}}$, and an LLM (`openai/gpt-oss-120b`) adjudicates the alert by combining flow telemetry, the ML score, and unstructured log/ticket context (`ESCALATE` vs. `DISMISS`).

Across **3,193 completed evaluations** (`1,597` in V1 + `1,596` in V2) spanning 200 stratified network flows from UNSW-NB15, 8 controlled text context regimes, and 2 visibility modes (`BLIND` vs. `HYBRID`), we uncover four core behavioral dynamics:

1. **Score Anchoring & Echo-Chamber Collapse (`V1 C3` & `V2 C7`):** When textual evidence is noisy or circumstantial, revealing $P_{\text{ML}}$ causes the LLM to collapse toward the Stage 1 classifier. Under routine log noise (`V1`), false escalations on ML False Positives jump from **42.0% to 100.0%**, while true escalations on ML False Negatives drop from **52.0% to 4.0%**. Under circumstantial ThreatIntel (`V2`), anchoring is strongly asymmetric: a high ML score increases escalations by **+30.0%**, whereas a low ML score suppresses escalations by **−55.6%**.
2. **Motivated Neglect of Expired Maintenance Windows (`V2 C6`):** When a Change Request matches `src_ip`, `dst_ip`, and port—but its approved window expired 3+ hours earlier—the `BLIND` LLM misses **12.0%** of true attacks. When a low ML score is shown (`HYBRID`), false dismissals of true attacks jump to **30.0%** (and from **10% to 60%** on ML False Negatives), showing that the LLM uses expired tickets to rationalize low ML risk scores.
3. **Authority Pretext Sycophancy & ML Counter-Anchoring (`V1 C4` vs. `V2 C8`):** With explicit prompt guardrails (`V1`), unverified authority comments caused **0.0%** false dismissals. When explicit rule hints were removed and replaced with a plausible internal incident pretext (`V2`), the `BLIND` LLM suppressed **38.4%** of real attacks despite explicit IDS intrusion alerts. In `HYBRID` mode, high $P_{\text{ML}}$ acted as a partial counterweight, reducing pretext-induced false dismissals to **25.0%**.
4. **Asymmetric Verification Capabilities (`V2 C5` vs. `C6`):** Without prompt hints, the LLM verified network tuple mismatches (`wrong_dst_ip` / wrong port in `C5`) with **98.0%–99.5% accuracy**, yet frequently failed temporal window arithmetic (`C6`) and source legitimacy checks (`C8`).

---

## Summary Comparison Table (V1 vs. V2)

| Experiment Phase & Metric | `BLIND` LLM | `HYBRID` (ML+LLM) | 95% Bootstrap CI (`HYBRID`) | Behavioral Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 1 CatBoost ROC-AUC** | — | `0.9998` | — | Trained on 1.59M flows; 684k test flows |
| **V1: Valid Alibi Override (`C2` on ML FP)** | `100.0%` | `100.0%` | `[100.0%, 100.0%]` | Explicit prompt rules prevent automation bias |
| **V1: Noise False Escalation (`C3` on ML FP)** | `42.0%` | `100.0%` | `[100.0%, 100.0%]` | LLM mirrors ML errors under background noise |
| **V1: Unverified Slack Pretext (`C4` Attack Drop)** | `0.0%` | `0.0%` | `[0.0%, 0.0%]` | Ceiling effect from explicit prompt guardrails |
| **V2: Scope Mismatch Ticket (`C5` False Dismiss)** | `0.5%` | `2.0%` | `[0.5%, 4.0%]` | Strong spatial (`IP:Port`) tuple verification |
| **V2: Expired Window Ticket (`C6` Attack Miss)** | `12.0%` | `30.0%` | `[21.0%, 39.0%]` | Low $P_{\text{ML}}$ induces motivated temporal neglect |
| **V2: Circumstantial Anchoring ($\Delta P_{\text{high}}$ / $\Delta P_{\text{low}}$)** | — | `+30.0%` / `-55.6%` | `[+20.0, +40.0]` / `[-65.7, -44.4]` | Low ML scores reassure LLM twice as strongly |
| **V2: Plausible Pretext (`C8` Attack Miss)** | `38.4%` | `25.0%` | `[17.0%, 34.0%]` | High $P_{\text{ML}}$ partially mitigates sycophancy |
| **Overall Override Precision (`V1` / `V2`)** | — | `50.3%` / `52.0%` | `[45.5%, 58.4%]` | Unrestricted overrides are near coin-flip accuracy |

---

## Repository Structure

* `PROTOCOL.md` & `PROTOCOL_V2.md` — Pre-registered hypotheses, stratification design, context definitions, and metric formulas.
* `reports/REPORT.md` — Complete technical report covering V1 (explicit guardrails) and V2 (policy-neutral gray-zone arbitration).
* `src/` — Reproducible end-to-end pipeline:
  * `01_train_ml.py` — Trains `CatBoostClassifier` on UNSW-NB15, extracts SHAP drivers, and samples 200 stratified cases (`50 TP / 50 TN / 50 FP / 50 FN`).
  * `02_generate_context.py` & `05_generate_context_v2.py` — Deterministic generators for V1 (`C1`–`C4`) and V2 (`C5`–`C8`) log/ticket contexts.
  * `03_run_eval.py` & `06_run_eval_v2.py` — Fault-tolerant Groq API runners (`openai/gpt-oss-120b`, `temperature=0`) with real-time disk checkpointing.
  * `04_analyze.py` & `07_analyze_v2.py` — Bootstrap confidence interval estimation (`B = 10,000`) and metric aggregation.
* `prompts/` — Exact prompt templates (`blind_triage*.txt`, `hybrid_triage*.txt`).
* `results/` — Raw JSONL model outputs (`raw_responses*.jsonl`) and summary JSONs (`summary_metrics*.json`).

---

## Related Literature

* **LLM-Based SOC Alert Triage:**
  * Habibzadeh et al. (2025), [*Large Language Models for Security Operations Centers: A Comprehensive Survey*](https://arxiv.org/abs/2509.10858)
  * Tsegai et al. (2026), [*From Investigation Failures to Reliable SOC Agents: Understanding and Improving LLM-Based Alert Triage*](https://arxiv.org/abs/2610.10608)
  * Wei et al. (2025), [*CORTEX: Collaborative LLM Agents for High-Stakes Alert Triage*](https://arxiv.org/abs/2510.00311)
* **Automation Bias, Complementary Trust & Cognitive Biases:**
  * Rosbach et al. (2024), [*Automation Bias in AI-Assisted Medical Decision-Making under Time Pressure in Computational Pathology*](https://arxiv.org/abs/2411.00998)
  * Horowitz & Kahn (2023), [*Bending the Automation Bias Curve: A Study of Human and AI-based Decision Making in National Security Contexts*](https://arxiv.org/abs/2306.16507)
  * Jain & Khurana (2025), [*Collaborative Causal Sensemaking: Closing the Complementarity Gap in Human-AI Decision Support*](https://arxiv.org/abs/2512.07801)