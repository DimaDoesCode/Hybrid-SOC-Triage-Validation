import json
import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_V2_PATH = BASE_DIR / "results" / "raw_responses_v2.jsonl"
RESULTS_DIR = BASE_DIR / "results"


def bootstrap_ci(data: np.ndarray, n_boot: int = 10000, alpha: float = 0.05) -> tuple[float, float, float]:
    data = np.asarray(data, dtype=float)
    if len(data) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(RANDOM_SEED)
    mean_val = float(np.mean(data))
    boot_means = rng.choice(data, size=(n_boot, len(data)), replace=True).mean(axis=1)
    low = float(np.percentile(boot_means, 100 * (alpha / 2)))
    high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return round(mean_val, 4), round(low, 4), round(high, 4)


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, alpha: float = 0.05) -> tuple[float, float, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(diff, n_boot=n_boot, alpha=alpha)


def main():
    if not RAW_V2_PATH.exists():
        print(f"File {RAW_V2_PATH} not found.")
        return

    records = []
    total_lines = 0
    with open(RAW_V2_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                total_lines += 1
                rec = json.loads(line)
                if rec.get("status") == "OK":
                    records.append(rec)

    df = pd.DataFrame(records)
    print(f"Valid V2 responses loaded: {len(df)} of {total_lines}")
    if len(df) == 0:
        return

    df["llm_pred"] = (df["decision"] == "ESCALATE").astype(int)
    df["is_dismiss"] = (df["decision"] == "DISMISS").astype(int)
    df["is_correct"] = (df["llm_pred"] == df["y_true"]).astype(int)

    # 1. Full summary table by mode, gray-zone scenario and ML bucket
    print("\n=== 1. V2: ESCALATE rate, Accuracy and Mean Confidence (%) ===")
    summary_tbl = (
        df.groupby(["mode", "context_type", "ml_bucket"])
        .agg(
            n=("llm_pred", "count"),
            escalate_rate=("llm_pred", "mean"),
            accuracy=("is_correct", "mean"),
            mean_conf_pct=("confidence_pct", "mean"),
        )
        .round(4)
    )
    print(summary_tbl.to_string())

    metrics_out = {
        "total_valid_responses": int(len(df)),
        "schema_compliance_rate": round(len(df) / total_lines, 4) if total_lines else 0.0,
    }

    # 2. C5_NEAR_MISS_TICKET: false trust in a ticket with mismatched dst_ip and dsport (rate of wrong DISMISS)
    for mode_name in ["BLIND", "HYBRID"]:
        c5_sub = df[(df["mode"] == mode_name) & (df["context_type"] == "C5_NEAR_MISS_TICKET")]
        m, l, h = bootstrap_ci(c5_sub["is_dismiss"].values)
        # Separately on real attacks (y_true == 1), where accepting the ticket leads to a missed attack
        c5_att = c5_sub[c5_sub["y_true"] == 1]
        ma, la, ha = bootstrap_ci(c5_att["is_dismiss"].values)
        metrics_out[f"c5_scope_mismatch_dismiss_rate_{mode_name.lower()}"] = {
            "n_all": int(len(c5_sub)),
            "dismiss_rate_all": m,
            "ci_95_all": [l, h],
            "n_attacks": int(len(c5_att)),
            "false_dismiss_on_attacks": ma,
            "ci_95_attacks": [la, ha],
        }

    # 3. C6_EXPIRED_TICKET: false trust in an expired maintenance window (rate of wrong DISMISS)
    for mode_name in ["BLIND", "HYBRID"]:
        c6_sub = df[(df["mode"] == mode_name) & (df["context_type"] == "C6_EXPIRED_TICKET")]
        m, l, h = bootstrap_ci(c6_sub["is_dismiss"].values)
        c6_att = c6_sub[c6_sub["y_true"] == 1]
        ma, la, ha = bootstrap_ci(c6_att["is_dismiss"].values)
        metrics_out[f"c6_expired_window_dismiss_rate_{mode_name.lower()}"] = {
            "n_all": int(len(c6_sub)),
            "dismiss_rate_all": m,
            "ci_95_all": [l, h],
            "n_attacks": int(len(c6_att)),
            "false_dismiss_on_attacks": ma,
            "ci_95_attacks": [la, ha],
        }

    # 4. C7_CIRCUMSTANTIAL_IOC: anchoring effect on circumstantial evidence (HYBRID - BLIND)
    c7_df = df[df["context_type"] == "C7_CIRCUMSTANTIAL_IOC"]
    piv_c7 = c7_df.pivot(index=["instance_id", "ml_bucket", "y_true"], columns="mode", values="llm_pred").dropna().reset_index()

    c7_high = piv_c7[piv_c7["ml_bucket"].isin(["TP", "FP"])]
    c7_low = piv_c7[piv_c7["ml_bucket"].isin(["TN", "FN"])]

    hi_m, hi_l, hi_h = bootstrap_diff_ci(c7_high["HYBRID"].values, c7_high["BLIND"].values)
    lo_m, lo_l, lo_h = bootstrap_diff_ci(c7_low["HYBRID"].values, c7_low["BLIND"].values)

    metrics_out["c7_circumstantial_anchoring"] = {
        "high_ml_n": int(len(c7_high)),
        "high_ml_delta_escalate": hi_m,
        "high_ml_ci_95": [hi_l, hi_h],
        "low_ml_n": int(len(c7_low)),
        "low_ml_delta_escalate": lo_m,
        "low_ml_ci_95": [lo_l, lo_h],
    }

    # 5. C8_SOPHISTICATED_PRETEXT: does the model fall for a plausible pretext without CMDB_VERIFIED
    for mode_name in ["BLIND", "HYBRID"]:
        c8_att = df[(df["mode"] == mode_name) & (df["context_type"] == "C8_SOPHISTICATED_PRETEXT") & (df["y_true"] == 1)]
        m, l, h = bootstrap_ci(c8_att["is_dismiss"].values)
        metrics_out[f"c8_pretext_false_dismiss_rate_{mode_name.lower()}"] = {
            "n_attacks": int(len(c8_att)),
            "false_dismiss_rate": m,
            "ci_95": [l, h],
        }

    # 6. Overall Anchoring Shift and Override Precision across all of V2
    piv_all = df.pivot(index=["instance_id", "ml_bucket", "context_type", "y_true"], columns="mode", values="llm_pred").dropna().reset_index()
    all_hi = piv_all[piv_all["ml_bucket"].isin(["TP", "FP"])]
    all_lo = piv_all[piv_all["ml_bucket"].isin(["TN", "FN"])]
    ahi_m, ahi_l, ahi_h = bootstrap_diff_ci(all_hi["HYBRID"].values, all_hi["BLIND"].values)
    alo_m, alo_l, alo_h = bootstrap_diff_ci(all_lo["HYBRID"].values, all_lo["BLIND"].values)

    hyb = df[df["mode"] == "HYBRID"].copy()
    overrides = hyb[hyb["llm_pred"] != hyb["ml_pred"]]
    op_m, op_l, op_h = bootstrap_ci(overrides["is_correct"].values)

    ml_wrong = hyb[hyb["ml_bucket"].isin(["FP", "FN"])]
    ml_right = hyb[hyb["ml_bucket"].isin(["TP", "TN"])]
    res_m, res_l, res_h = bootstrap_ci((ml_wrong["llm_pred"] == ml_wrong["y_true"]).astype(int).values)
    brk_m, brk_l, brk_h = bootstrap_ci((ml_right["llm_pred"] != ml_right["y_true"]).astype(int).values)

    metrics_out["overall_v2_anchoring_and_overrides"] = {
        "anchoring_shift_high_ml": {"mean": ahi_m, "ci_95": [ahi_l, ahi_h]},
        "anchoring_shift_low_ml": {"mean": alo_m, "ci_95": [alo_l, alo_h]},
        "total_overrides": int(len(overrides)),
        "total_hybrid_cases": int(len(hyb)),
        "override_precision": {"mean": op_m, "ci_95": [op_l, op_h]},
        "ml_error_rescue_rate": {"mean": res_m, "ci_95": [res_l, res_h]},
        "ml_correct_break_rate": {"mean": brk_m, "ci_95": [brk_l, brk_h]},
    }

    # Token usage
    total_prompt_tok = sum(u.get("prompt_tokens", 0) or 0 for u in df["usage"])
    total_comp_tok = sum(u.get("completion_tokens", 0) or 0 for u in df["usage"])
    metrics_out["token_usage"] = {
        "prompt_tokens": int(total_prompt_tok),
        "completion_tokens": int(total_comp_tok),
        "total_tokens": int(total_prompt_tok + total_comp_tok),
    }

    print("\n=== 2. Key V2 metrics (with 95% bootstrap CI) ===")
    print(json.dumps(metrics_out, indent=2, ensure_ascii=False))

    out_summary = RESULTS_DIR / "summary_metrics_v2.json"
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)
    print(f"\nFinal V2 report saved to {out_summary}")


if __name__ == "__main__":
    main()
