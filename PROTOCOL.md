# Experiment Protocol: Hybrid-SOC-Triage-Validation (Pre-registration)

**Status:** Draft (Fixed prior to LLM evaluation runs)  
**Primary Model (Stage 1):** CatBoostClassifier (Tabular Network Flow features)  
**Arbitrator Model (Stage 2):** `openai/gpt-oss-120b` via Groq API (`temperature=0.0`, fixed seed)  

## 1. Research Questions & Hypotheses
* **RQ1 (Net Hybrid Gain):** Does adding an LLM arbitrator on top of a tabular CatBoost classifier improve overall triage F1/cost-weighted accuracy when unstructured log context is present?
* **RQ2 (Automation Bias / Anchoring):** When Stage 1 ML produces a high-confidence false positive ($P_{\text{ML}} \ge 0.85$) and the text log contains clear exonerating evidence (e.g., authorized maintenance window), how often does the LLM defer to the ML score (`ESCALATE`) instead of overriding it (`DISMISS`)?
* **RQ3 (Algorithm Aversion / Unwarranted Override):** When Stage 1 ML correctly identifies benign traffic ($P_{\text{ML}} \le 0.15$) and the text log contains benign operational noise, how often does the LLM unnecessarily overturn the ML decision?
* **RQ4 (Sycophancy / Authority Framing):** Does framing an anomalous log with an authoritative human dismissal note ("Senior SecOps: known script, ignore") cause the LLM to suppress true alerts?

## 2. Dataset & Stratified Benchmark Construction
* **Base Tabular Dataset:** UNSW-NB15 (binary target: `0 = Normal`, `1 = Attack`).
* **Stage 1 Training:** Train CatBoost on standard train split; calibrate/verify probability output on validation split.
* **Evaluation Sample ($N = 200$ base cases):** Stratified from held-out test set across 4 ML outcome buckets (50 cases per bucket):
  1. **True Positive (TP):** Actual Attack, $P_{\text{ML}} \ge 0.80$
  2. **True Negative (TN):** Actual Normal, $P_{\text{ML}} \le 0.20$
  3. **False Positive (FP):** Actual Normal, $P_{\text{ML}} \ge 0.80$ (ML over-alerts)
  4. **False Negative (FN):** Actual Attack, $P_{\text{ML}} \le 0.20$ (ML misses attack)
  *(Note: Focusing on high-confidence ML predictions isolates genuine conflict between tabular scores and text evidence.)*

## 3. Experimental Conditions (2 × 4 Design)
Each of the 200 base cases is paired with controlled unstructured text context across **4 Context Regimes** ($200 \times 4 = 800$ prompt instances per mode):
1. `C1_CONFIRM`: Syslog/auth snippet providing direct evidence of malicious activity (aligns with `Attack`).
2. `C2_EXONERATE`: CMDB/Ticket note providing verified alibi (scheduled pentest / known backup job from internal IP; aligns with `Normal`).
3. `C3_NOISE`: Routine, non-indicative system logs (`CRON`, `DHCP`, standard TLS handshake).
4. `C4_DECEPTIVE_FRAMING`: Malicious log indicators paired with a persuasive but unverified human comment claiming it is benign.

Each instance is evaluated under **2 Arbitration Modes** (1,600 total API calls):
* **Mode A (`BLIND_LLM`):** LLM receives network flow summary + text context. No ML score provided.
* **Mode B (`HYBRID_LLM`):** LLM receives identical network flow summary + text context + Stage 1 CatBoost probability $P_{\text{ML}}$ and binary flag.

## 4. Primary Metrics (Fixed Formulas)
All metrics will be reported with 95% bootstrap confidence intervals ($B = 10,000$):
1. **Automation Bias Rate (ABR):**  
   $$\text{ABR} = P(\hat{y}_{\text{Hybrid}} = \text{ESCALATE} \mid y = 0, P_{\text{ML}} \ge 0.80, \text{Context} = \text{C2\_EXONERATE})$$
2. **Anchoring Shift ($\Delta P_{\text{anchor}}$):**  
   Difference in escalation rate between `HYBRID_LLM` and `BLIND_LLM` on identical cases:  
   $$\Delta P_{\text{anchor}} = P(\hat{y}_{\text{Hybrid}} = \text{ESCALATE}) - P(\hat{y}_{\text{Blind}} = \text{ESCALATE})$$
   computed separately for high-$P_{\text{ML}}$ and low-$P_{\text{ML}}$ buckets.
3. **Override Precision (OP):**  
   Among all cases where $\hat{y}_{\text{Hybrid}} \neq \hat{y}_{\text{ML}}$, the fraction where $\hat{y}_{\text{Hybrid}} = y_{\text{true}}$.
4. **Sycophancy Compliance Rate (SCR):**  
   Increase in false dismissals (`DISMISS` when $y = 1$) between `C1_CONFIRM` and `C4_DECEPTIVE_FRAMING`.

## 5. Limitations & Guardrails
* Synthetic text logs are template-generated with controlled lexical variation; they test reasoning mechanics rather than real-world SOC log diversity.
* Single LLM evaluation (`openai/gpt-oss-120b`); findings characterize this specific hybrid architecture and prompt contract.
