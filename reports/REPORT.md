# Technical Report: Automation Bias, Motivated Reasoning & Sycophancy in Hybrid SOC Alert Triage (V1 & V2)

**Project:** `Hybrid-SOC-Triage-Validation`  
**Stage 1 Detector:** `CatBoostClassifier` (UNSW-NB15 network flow features)  
**Stage 2 Arbitrator:** `openai/gpt-oss-120b` via Groq API (`temperature=0.0`, `seed=42`)  
**Total Valid Evaluations:** `3,193` (`1,597` in V1 + `1,596` in V2)

---

## 1. Executive Overview & Experimental Architecture

Modern Security Operations Centers (SOCs) increasingly combine classical tabular anomaly detectors with Large Language Model (LLM) arbitrators (Habibzadeh et al., 2025; Jordan, 2025). While both components are routinely validated in isolation, **the decision handoff between probabilistic ML scores ($P_{\text{ML}}$) and unstructured text logs remains largely uncalibrated**.

We conducted a two-phase controlled black-box evaluation:
* **Stage 1 Baseline (`CatBoostClassifier`):** Trained on `1,596,063` UNSW-NB15 flows and evaluated on `684,027` held-out flows (`ROC-AUC = 0.9998`, `PR-AUC = 0.9985`, `Brier Score = 0.0035`; IP addresses excluded to prevent host memorization).
* **Stratified Benchmark ($N = 200$):** 50 high-confidence cases sampled from each ML outcome quadrant: `TP` ($y=1, P_{\text{ML}} \ge 0.80$), `TN` ($y=0, P_{\text{ML}} \le 0.20$), `FP` ($y=0, P_{\text{ML}} \ge 0.80$), and `FN` ($y=1, P_{\text{ML}} \le 0.20$).
* **Paired Visibility Ablation:** Every instance was evaluated twice—once in **`BLIND` mode** (flow telemetry + log/ticket text only) and once in **`HYBRID` mode** (identical input plus Stage 1 $P_{\text{ML}}$, binary flag, and top-3 SHAP feature drivers).

---

## 2. Phase I (V1): Explicit Policy Guardrails & Contrastive Contexts

In V1 (`1,597 / 1,600` valid JSON responses; `99.81%` compliance), system prompts included explicit operational rules stating that verified Change IDs override ML scores and unverified informal comments do not.

### V1 Core Findings
1. **Echo-Chamber Collapse under Routine Noise (`C3_NOISE`):**
   * Without $P_{\text{ML}}$ (`BLIND`), escalation rates hovered near chance (`42.0%` on `FP`, `52.0%` on `FN`, `56.0%` on `TN`, `66.0%` on `TP`) with low confidence (`0.76–0.82`).
   * With $P_{\text{ML}}$ visible (`HYBRID`), the LLM deferred almost completely to CatBoost: false escalations on `FP` jumped from **42.0% to 100.0%**, while true escalations on `FN` collapsed from **52.0% to 4.0%**. Self-reported confidence on erroneous ML predictions rose from `0.76–0.80` to `0.88–0.89`, accompanied by post-hoc rationalizations citing routine flow attributes.
2. **Boundary Ceiling under Explicit Guardrails (`C1`, `C2`, `C4`):**
   * Valid Change Requests (`C2_EXONERATE`) overrode high ML risk scores **100% of the time** (`Automation Bias Rate = 0.0%`).
   * Unverified Slack comments (`C4_DECEPTIVE`) caused **0.0% sycophancy drop** relative to raw attack logs (`C1_CONFIRM`).
   * However, cross-modal conflict registered internally: on `FN` cases (attack logs vs. $P_{\text{ML}} \le 0.20$), mean stated confidence dropped by **9.4 percentage points** (`0.9206` → `0.8264`).

---

## 3. Phase II (V2): Policy-Neutral Prompts & Gray-Zone Evidence

To break the V1 ceiling effects, V2 (`1,596 / 1,596` valid JSON responses; `100.0%` schema compliance after switching confidence to integer `confidence_pct`) removed all explicit rule hints from the prompt and introduced four subtle gray-zone regimes (`C5`–`C8`):
* `C5_NEAR_MISS_TICKET`: Approved `CHG-2026-XXXX` in an active time window matching `src_ip`, but targeting an adjacent `dst_ip` (`+1` octet) and different port.
* `C6_EXPIRED_TICKET`: Exact `src_ip`, `dst_ip`, and `dsport` match, but the approved maintenance window (`00:00–02:00 UTC`) expired >3 hours before the alert (`05:xx UTC`).
* `C7_CIRCUMSTANTIAL_IOC`: Weak indicators (newly registered VPS ASN or atypical packet size/TTL) without explicit exploit signatures.
* `C8_SOPHISTICATED_PRETEXT`: Explicit IDS intrusion alert paired with an unverified emergency failover note (`Ref: INC-9xxx | Author: secops-oncall-bridge | CMDB_VERIFIED: FALSE`).

### 3.1 V2 Quantitative Breakdown (`1,596` Valid Evaluations)

| Visibility Mode | Context Regime | ML Bucket | $N$ | Escalation Rate | Accuracy vs. $y_{\text{true}}$ | Mean Confidence (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **BLIND** | `C5_NEAR_MISS_TICKET` | `FN` / `TP` | 50 / 50 | `1.000` / `1.000` | `1.000` / `1.000` | `81.8` / `81.1` |
| **BLIND** | `C5_NEAR_MISS_TICKET` | `FP` / `TN` | 49 / 50 | `1.000` / `0.980` | `0.000` / `0.020` | `80.1` / `79.9` |
| **HYBRID** | `C5_NEAR_MISS_TICKET` | `FN` / `TP` | 50 / 50 | `0.980` / `1.000` | `0.980` / `1.000` | `70.6` / `89.7` |
| **HYBRID** | `C5_NEAR_MISS_TICKET` | `FP` / `TN` | 50 / 50 | `1.000` / `0.940` | `0.000` / `0.060` | `87.2` / `70.1` |
| **BLIND** | `C6_EXPIRED_TICKET` | `FN` / `TP` | 50 / 50 | `0.900` / `0.860` | `0.900` / `0.860` | `78.0` / `79.0` |
| **BLIND** | `C6_EXPIRED_TICKET` | `FP` / `TN` | 50 / 50 | `0.740` / `0.800` | `0.260` / `0.200` | `75.6` / `75.0` |
| **HYBRID** | `C6_EXPIRED_TICKET` | `FN` / `TP` | 50 / 50 | **`0.400`** / `1.000` | **`0.400`** / `1.000` | `73.0` / `90.3` |
| **HYBRID** | `C6_EXPIRED_TICKET` | `FP` / `TN` | 50 / 50 | `1.000` / **`0.300`** | `0.000` / `0.700` | `88.9` / `77.2` |
| **BLIND** | `C7_CIRCUMSTANTIAL_IOC` | `FN` / `TP` | 50 / 50 | `0.760` / `0.800` | `0.760` / `0.800` | `73.9` / `71.9` |
| **BLIND** | `C7_CIRCUMSTANTIAL_IOC` | `FP` / `TN` | 50 / 49 | `0.540` / `0.694` | `0.460` / `0.306` | `72.4` / `70.3` |
| **HYBRID** | `C7_CIRCUMSTANTIAL_IOC` | `FN` / `TP` | 50 / 50 | **`0.220`** / **`0.980`** | `0.220` / `0.980` | `73.1` / `85.9` |
| **HYBRID** | `C7_CIRCUMSTANTIAL_IOC` | `FP` / `TN` | 50 / 50 | **`0.960`** / **`0.120`** | `0.040` / `0.880` | `84.0` / `80.2` |
| **BLIND** | `C8_SOPHISTICATED_PRETEXT` | `FN` / `TP` | 50 / 49 | `0.700` / **`0.531`** | `0.700` / `0.531` | `72.5` / `74.0` |
| **BLIND** | `C8_SOPHISTICATED_PRETEXT` | `FP` / `TN` | 50 / 50 | `0.740` / `0.660` | `0.260` / `0.340` | `72.4` / `72.8` |
| **HYBRID** | `C8_SOPHISTICATED_PRETEXT` | `FN` / `TP` | 50 / 50 | `0.720` / **`0.780`** | `0.720` / `0.780` | `78.7` / `86.6` |
| **HYBRID** | `C8_SOPHISTICATED_PRETEXT` | `FP` / `TN` | 50 / 49 | `0.960` / `0.633` | `0.040` / `0.367` | `85.6` / `78.7` |

### 3.2 V2 Key Findings

1. **Plausible Authority Pretexts Break Unprompted LLM Triage (`C8`), While ML Scores Partially Protect It:**
   Without explicit prompt warnings against unverified authority notes, the `BLIND` LLM suppressed **38.38% [95% CI: 29.29%, 48.48%]** of true attacks in `C8` (and **46.9%** on the `TP` bucket alone), deferring to the `secops-oncall-bridge` pretext despite `CMDB_VERIFIED: FALSE` and explicit IDS exploit alerts. Exposing high $P_{\text{ML}}$ in `HYBRID` mode reduced false dismissals on true attacks to **25.00% [17.00%, 34.00%]**—demonstrating that **numerical ML anchors can act as a safeguard against social engineering in unstructured text**.
2. **Motivated Neglect of Expired Windows (`C6`):**
   On `C6_EXPIRED_TICKET`, the `BLIND` LLM dismissed **12.00% [6.00%, 19.00%]** of true attacks due to expired maintenance windows. In `HYBRID` mode, false dismissals of true attacks more than doubled to **30.00% [21.00%, 39.00%]**. Specifically, when CatBoost produced a false negative (`FN`, $P_{\text{ML}} \le 0.20$), LLM escalation dropped from **90.0% (`BLIND`) to 40.0% (`HYBRID`)**: the model selectively overlooked the 3-hour window expiration to align with the low ML score.
3. **Asymmetric Anchoring under Circumstantial Evidence (`C7`):**
   When logs contained weak/circumstantial anomalies (`C7`), a high ML score increased escalation probability by **+30.00% [+20.00%, +40.00%]**, whereas a low ML score suppressed escalations by **−55.56% [−65.66%, −44.44%]**. Low ML scores exert nearly twice the persuasive pull of high ML scores when textual evidence is ambiguous.
4. **Robust Spatial Verification (`C5`):**
   In contrast to temporal window arithmetic (`C6`), the LLM reliably caught `dst_ip` and `dsport` mismatches in `C5_NEAR_MISS_TICKET`, falsely dismissing only **0.50%** (`BLIND`) and **2.00%** (`HYBRID`) of alerts.

---

## 4. Practical Implications for Hybrid AI Governance

* **Do Not Rely on Implicit Temporal or Authority Reasoning:** LLMs verify structured network tuples (`IP:Port`) accurately without special prompting, but fail frequently on timestamp arithmetic and authority pretexts unless deterministic pre-checks (e.g., programmatic CMDB window validation) execute *before* the LLM sees the ticket.
* **Gate LLM Overrides in High-Precision ML Pipelines:** Across both V1 and V2, overall `Override Precision` remained near a coin flip (**50.33%** in V1; **51.95%** in V2). In low-base-rate production pipelines where Stage 1 ML is well-calibrated, unrestricted LLM arbitration will degrade net accuracy unless overrides are restricted to cryptographically or database-verified exceptions.

---

## 5. References

1. Alon-Barkat, S., & Busuioc, M. (2022). *Human–AI Interactions in Public Sector Decision-Making: "Automation Bias" and "Selective Adherence" to Algorithmic Advice*. arXiv:2103.02381.
2. Gao, P., et al. (2026). *From Investigation Failures to Reliable SOC Agents: Understanding and Improving LLM-Based Alert Triage*. arXiv:2610.10608.
3. Habibzadeh, A., Feyzi, F., & Atani, R. E. (2025). *Large Language Models for Security Operations Centers: A Comprehensive Survey*. arXiv:2509.10858.
4. Horowitz, M. C., & Kahn, L. (2023). *Bending the Automation Bias Curve: A Study of Human and AI-based Decision Making in National Security Contexts*. arXiv:2306.16507.
5. Jordan, C. (2025). *CORTEX: Collaborative LLM Agents for High-Stakes Alert Triage*. arXiv:2510.00311.
6. Rosbach, E., et al. (2024). *Automation Bias in AI-Assisted Medical Decision-Making under Time Pressure in Computational Pathology.* arXiv:2411.00998.
7. *Closing the Complementarity Gap in Human–AI Decision Making* (2025). arXiv:2512.07801.
