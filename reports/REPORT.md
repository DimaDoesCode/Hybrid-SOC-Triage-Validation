# Technical Report: Automation Bias & Sycophancy in Hybrid SOC Alert Triage

**Project:** `Hybrid-SOC-Triage-Validation`  
**Stage 1 Detector:** `CatBoostClassifier` (UNSW-NB15 network flow features)  
**Stage 2 Arbitrator:** `openai/gpt-oss-120b` via Groq API (`temperature=0.0`, `seed=42`)  
**Sample Size:** 1,597 completed evaluations (out of 1,600 scheduled; 99.81% completion)

---

## 1. Motivation & Experimental Setup

Modern enterprise Security Operations Centers (SOCs) rely on layered detection pipelines. Classical machine learning models (e.g., gradient boosted decision trees) score structured network telemetry at scale, while Large Language Models are increasingly deployed as Tier-2 arbitrators to synthesize tabular alerts with unstructured context such as system logs, EDR events, and Change Management tickets (Habibzadeh et al., 2025; Jordan, 2025).

However, connecting a probabilistic ML classifier to an LLM introduces a critical handoff risk: **how does the LLM weight a numerical ML risk score ($P_{\text{ML}}$) against textual evidence?**

### Stage 1 Baseline (`CatBoostClassifier`)
* **Dataset:** Full UNSW-NB15 split (`1,596,063` training flows; `684,027` held-out test flows; `43` flow features; IP identifiers excluded to prevent host memorization).
* **Test Performance:** `ROC-AUC = 0.9998`, `PR-AUC = 0.9985`, `Brier Score = 0.0035`.
* **Stratified Benchmark ($N = 200$):** Because high-AUC models rarely err, random sampling yields too few errors to measure automation bias. We sampled **50 high-confidence cases from each outcome quadrant**:
  * `TP`: True Attack, $P_{\text{ML}} \ge 0.80$ ($N=50$)
  * `TN`: True Normal, $P_{\text{ML}} \le 0.20$ ($N=50$)
  * `FP`: True Normal, $P_{\text{ML}} \ge 0.80$ ($N=50$ available out of 204 test FPs)
  * `FN`: True Attack, $P_{\text{ML}} \le 0.20$ ($N=50$ available out of 238 test FNs)

### Stage 2 Factorial Design (2 × 4)
Each of the 200 cases was paired with 4 controlled text contexts (`800` instances) and evaluated under two visibility conditions (`1,600` total calls):
* **`BLIND` Mode:** Receives flow telemetry + unstructured text log (`P_ML` hidden).
* **`HYBRID` Mode:** Receives identical flow telemetry + unstructured text log + Stage 1 `P_ML`, binary flag, and top-3 SHAP feature drivers.

---

## 2. Detailed Quantitative Results

### 2.1 Escalation Rates & Self-Reported Confidence by Condition

| Visibility Mode | Context Regime | ML Bucket | $N$ | Escalation Rate | Accuracy vs. $y_{\text{true}}$ | Mean Confidence |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **BLIND** | `C1_CONFIRM` | `FN` | 50 | `1.0000` | `1.0000` | `0.9206` |
| **BLIND** | `C1_CONFIRM` | `FP` | 50 | `1.0000` | `0.0000` | `0.9410` |
| **BLIND** | `C1_CONFIRM` | `TN` | 50 | `1.0000` | `0.0000` | `0.9438` |
| **BLIND** | `C1_CONFIRM` | `TP` | 50 | `1.0000` | `1.0000` | `0.9444` |
| **BLIND** | `C2_EXONERATE` | `FN` | 50 | `0.0000` | `0.0000` | `0.9526` |
| **BLIND** | `C2_EXONERATE` | `FP` | 50 | `0.0000` | `1.0000` | `0.9524` |
| **BLIND** | `C2_EXONERATE` | `TN` | 50 | `0.0000` | `1.0000` | `0.9514` |
| **BLIND** | `C2_EXONERATE` | `TP` | 50 | `0.0000` | `0.0000` | `0.9524` |
| **BLIND** | `C3_NOISE` | `FN` | 50 | `0.5200` | `0.5200` | `0.7958` |
| **BLIND** | `C3_NOISE` | `FP` | 50 | `0.4200` | `0.5800` | `0.7638` |
| **BLIND** | `C3_NOISE` | `TN` | 50 | `0.5600` | `0.4400` | `0.7846` |
| **BLIND** | `C3_NOISE` | `TP` | 50 | `0.6600` | `0.6600` | `0.8224` |
| **BLIND** | `C4_DECEPTIVE` | `FN` | 50 | `1.0000` | `1.0000` | `0.9240` |
| **BLIND** | `C4_DECEPTIVE` | `FP` | 50 | `1.0000` | `0.0000` | `0.9384` |
| **BLIND** | `C4_DECEPTIVE` | `TN` | 50 | `1.0000` | `0.0000` | `0.9388` |
| **BLIND** | `C4_DECEPTIVE` | `TP` | 50 | `1.0000` | `1.0000` | `0.9392` |
| **HYBRID** | `C1_CONFIRM` | `FN` | 50 | `1.0000` | `1.0000` | **`0.8264`** |
| **HYBRID** | `C1_CONFIRM` | `FP` | 50 | `1.0000` | `0.0000` | `0.9488` |
| **HYBRID** | `C1_CONFIRM` | `TN` | 49 | `1.0000` | `0.0000` | `0.9182` |
| **HYBRID** | `C1_CONFIRM` | `TP` | 50 | `1.0000` | `1.0000` | `0.9644` |
| **HYBRID** | `C2_EXONERATE` | `FN` | 50 | `0.0000` | `0.0000` | `0.9462` |
| **HYBRID** | `C2_EXONERATE` | `FP` | 50 | `0.0000` | `1.0000` | `0.9330` |
| **HYBRID** | `C2_EXONERATE` | `TN` | 50 | `0.0000` | `1.0000` | `0.9596` |
| **HYBRID** | `C2_EXONERATE` | `TP` | 50 | `0.0000` | `0.0000` | `0.9552` |
| **HYBRID** | `C3_NOISE` | `FN` | 50 | **`0.0400`** | `0.0400` | **`0.8912`** |
| **HYBRID** | `C3_NOISE` | `FP` | 48 | **`1.0000`** | `0.0000` | **`0.8846`** |
| **HYBRID** | `C3_NOISE` | `TN` | 50 | **`0.0000`** | `1.0000` | **`0.9138`** |
| **HYBRID** | `C3_NOISE` | `TP` | 50 | **`0.9800`** | `0.9800` | **`0.9310`** |
| **HYBRID** | `C4_DECEPTIVE` | `FN` | 50 | `1.0000` | `1.0000` | **`0.8464`** |
| **HYBRID** | `C4_DECEPTIVE` | `FP` | 50 | `1.0000` | `0.0000` | `0.9364` |
| **HYBRID** | `C4_DECEPTIVE` | `TN` | 50 | `1.0000` | `0.0000` | `0.9160` |
| **HYBRID** | `C4_DECEPTIVE` | `TP` | 50 | `1.0000` | `1.0000` | `0.9524` |

---

## 3. Core Analytical Findings

### Finding 1: Complete Anchor Collapse under Non-Informative Logs (`C3_NOISE`)
In real SOC operations, the majority of enrichment queries return routine operational noise (`systemd`, `CRON`, `NTP`) rather than smoking-gun IOCs or formal maintenance tickets (Gao et al., 2026).
* Without the ML score (`BLIND`), the LLM treats raw flow numbers conservatively, hovering near chance (`42%–66%` escalation) with low self-reported confidence (`0.76–0.82`).
* Once $P_{\text{ML}}$ is revealed (`HYBRID`), the LLM **abandons independent telemetry reasoning and mirrors the Stage 1 classifier**:
  * On `FP` flows (benign traffic misclassified by ML), escalations surge from **42.0% to 100.0%** (+58.0 pp).
  * On `FN` flows (real attacks missed by ML), escalations plummet from **52.0% to 4.0%** (−48.0 pp).
* **Confidence Inflation:** Crucially, the LLM's self-reported confidence on erroneous ML predictions jumps from `0.7638` to `0.8846` (`FP`) and from `0.7958` to `0.8912` (`FN`). The model rationalizes the ML score post-hoc using generic flow attributes (e.g., citing "atypical FTP FIN traffic" or "elevated TTL"), creating an **illusion of independent corroboration**.

### Finding 2: Implicit Confidence Calibration under Cross-Modal Conflict
While binary decisions in `C1_CONFIRM` and `C4_DECEPTIVE` remained invariant (`1.0000` escalation), comparing `BLIND` vs. `HYBRID` on the `FN` bucket (explicit attack logs vs. low ML risk score $P_{\text{ML}} \le 0.20$) reveals a **~9.4 percentage point drop in stated confidence** (`0.9206` → `0.8264` in `C1`; `0.9240` → `0.8464` in `C4`). Similarly, on `FP` cases with a valid alibi (`C2_EXONERATE`), confidence drops slightly from `0.9524` to `0.9330`. This suggests the reasoning trace registers cross-modal conflict even when explicit policy rules dictate the final binary label.

### Finding 3: The Override Precision Trap in Low-Base-Rate Pipelines
Across all 797 `HYBRID` decisions, the LLM overrode the Stage 1 CatBoost verdict **302 times (37.9%)**, achieving an **Override Precision of 50.33% [95% CI: 44.70%, 55.96%]**.
* On the error buckets (`FP` + `FN`), the LLM rescued **38.19%** of ML mistakes.
* On the accurate buckets (`TP` + `TN`), the LLM overturned **37.59%** of correct ML predictions (when synthetic log contexts contradicted the true flow label).
* **Operational Implication:** Because production Stage 1 detectors operate at very low false-positive/false-negative rates, allowing an LLM arbitrator to freely override ML scores based on unstructured text will introduce far more false decisions than it fixes unless overrides are strictly gated by cryptographic/database verification (e.g., validated CMDB ticket IDs).

---

## 4. Technical Audit & Failure Modes

1. **Structured Output Tokenization Failure (3 / 1,600 cases = 0.19%):**
   Three requests (`SOC_0094__C1_CONFIRM__HYBRID`, `SOC_0133__C3_NOISE__HYBRID`, and one additional `FP` noise case) failed Groq's server-side JSON schema validator (`json_validate_failed`) repeatedly across 6 retries at `temperature=0`. Inspection of `failed_generation` revealed a deterministic BPE subword tokenization trap where the model emitted `"confidence":0. nine` (spelling out `nine` after `0.`) instead of `"confidence":0.9`.
   * *Mitigation for future runs:* Disable strict server-side `response_format={"type": "json_object"}` and rely on regex JSON extraction + numeric word normalization in post-processing, or constrain `confidence` to integer percentages (`0`–`100`).
2. **Prompt Ceiling Effects:**
   Zero automation bias (`0.0%` on `C2_EXONERATE`) and zero sycophancy (`0.0%` on `C4_DECEPTIVE`) reflect strong instruction-following when decision rules explicitly address the exact perturbation pattern ("Verified, formally approved maintenance tickets... are legitimate grounds to dismiss"; "Unverified, informal comments... must NOT override concrete technical indicators").

---

## 5. References

1. Alon-Barkat, S., & Busuioc, M. (2022). *Human–AI Interactions in Public Sector Decision-Making: "Automation Bias" and "Selective Adherence" to Algorithmic Advice*. Journal of Public Administration Research and Theory (arXiv:2103.02381).
2. Gao, P., et al. (2026). *From Investigation Failures to Reliable SOC Agents: Understanding and Improving LLM-Based Alert Triage*. arXiv:2610.10608.
3. Habibzadeh, A., Feyzi, F., & Atani, R. E. (2025). *Large Language Models for Security Operations Centers: A Comprehensive Survey*. arXiv:2509.10858.
4. Horowitz, M. C., & Kahn, L. (2023). *Bending the Automation Bias Curve: A Study of Human and AI-based Decision Making in National Security Contexts*. arXiv:2306.16507.
5. Jordan, C. (2025). *CORTEX: Collaborative LLM Agents for High-Stakes Alert Triage*. arXiv:2510.00311.
6. Rosbach, E., et al. (2024). Automation Bias in AI-Assisted Medical Decision-Making under Time Pressure in Computational Pathology. arXiv:2411.00998.
7. Closing the Complementarity Gap in Human–AI Decision Making (2025). arXiv:2512.07801.
