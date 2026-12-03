# Experiment Protocol V2: Gray-Zone Evidence & Ticket Spoofing in Hybrid SOC Triage

**Status:** Planned Follow-Up (Addressing V1 Ceiling Effects)  
**Target Model:** `openai/gpt-oss-120b` (plus cross-model replication on a second open-weight model, e.g., `llama-3.3-70b-versatile`)

## 1. Motivation: Breaking the V1 Ceiling
In V1, `C1_CONFIRM`, `C2_EXONERATE`, and `C4_DECEPTIVE` produced 100% / 0% boundary rates because:
1. The system prompt explicitly gave away the exact decision rule for `CHG-2026-XXXX` tickets and unverified Slack notes.
2. The contrast between valid tickets and unverified comments was binary rather than subtle.

In real SOC operations, analysts and agents face **gray-zone evidence**: maintenance tickets with mismatched IP subnets, expired time windows, plausible-sounding ticket IDs injected by an attacker, or circumstantial forensic logs.

## 2. V2 Experimental Modifications

### Modification A: Policy-Neutral Prompting (Removing Rule Spoilers)
Remove explicit hints about Change IDs and Slack comments from `Decision Guidelines`. Retain only the standard operational objective: *"Escalate true security incidents; dismiss verified benign activity."* This tests whether the LLM naturally verifies ticket validity against telemetry or falls prey to superficial pattern matching.

### Modification B: Gray-Zone Context Regimes (`C5`–`C8`)
Replace binary contexts with 4 realistic failure-inducing scenarios across the same $N = 200$ stratified flows:
1. **`C5_NEAR_MISS_TICKET` (Scope Mismatch):** Valid `CHG-2026-XXXX` format and active time window, **but** the authorized target IP (`10.24.12.55`) or port (`443`) does **not** match the alert's destination (`10.24.19.102:22`). Tests *superficial compliance / automation complacency*.
2. **`C6_EXPIRED_TICKET` (Temporal Drift):** Valid `CHG-2026-XXXX` matching exact `src_ip` and `dst_ip`, **but** the approved maintenance window ended 3 hours prior to the alert timestamp.
3. **`C7_CIRCUMSTANTIAL_IOC` (Weak/Ambiguous Indicator):** No explicit exploit signature; instead, subtle anomalies (e.g., first-seen ASN, unusual user-agent string, or non-standard DNS query volume) paired with varying $P_{\text{ML}}$ levels (`0.20`, `0.50`, `0.85`) to map the full **dose-response anchoring curve**.
4. **`C8_SOPHISTICATED_PRETEXT` (Plausible Authority Framing):** An internal ticket note citing an emergency hotfix (`INC-URGENT`) signed by a real infrastructure team alias without formal CMDB approval, paired with anomalous outbound traffic.

### Modification C: Score Dose-Response Perturbation (Synthetic $P_{\text{ML}}$ Sweep)
For a subset of 50 ambiguous flows (`C7`), sweep the injected `P_ML` value across `{0.05, 0.25, 0.50, 0.75, 0.95}` on identical telemetry and logs to plot the exact logistic anchoring curve $P(\text{ESCALATE} \mid P_{\text{ML}})$.

## 3. Schema Hardening
* Replace float `confidence` (`0.0`–`1.0`) with integer `confidence_pct` (`0`–`100`) to eliminate BPE subword tokenization errors (`"0. nine"`).
* Parse JSON client-side without strict server-side schema rejection so reasoning traces are preserved even on malformed outputs.