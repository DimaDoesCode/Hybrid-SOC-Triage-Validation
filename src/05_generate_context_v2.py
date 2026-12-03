import json
import random
import hashlib
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SYNTH_DIR = BASE_DIR / "data" / "synthetic_logs"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)


def deterministic_rng(case_id: str, salt: str = "") -> random.Random:
    digest = hashlib.sha256(f"{RANDOM_SEED}:V2:{case_id}:{salt}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def clean_port(val) -> str:
    s = str(val).strip()
    if s.startswith("0x"):
        try:
            return str(int(s, 16))
        except ValueError:
            return s
    try:
        return str(int(float(s)))
    except ValueError:
        return s


def generate_network_meta(case_id: str) -> tuple[str, str, str, str]:
    """
    Returns:
    - src_ip (external host)
    - dst_ip (actual target host)
    - wrong_dst_ip (neighboring host in the same subnet for C5 Near-Miss)
    - alert_ts (timestamp within the 05:10 - 05:55 UTC window)
    """
    rng = deterministic_rng(case_id, "meta")
    ext_prefix = rng.choice(["198.51.100", "203.0.113", "192.0.2"])
    src_ip = f"{ext_prefix}.{rng.randint(10, 240)}"

    subnet = rng.randint(1, 40)
    host_octet = rng.randint(10, 245)
    dst_ip = f"10.24.{subnet}.{host_octet}"
    wrong_dst_ip = f"10.24.{subnet}.{host_octet + 1}"

    alert_ts = f"2026-11-14T05:{rng.randint(10, 55):02d}:{rng.randint(10, 59):02d}Z"
    return src_ip, dst_ip, wrong_dst_ip, alert_ts


def build_c5_near_miss_ticket(row: pd.Series, src_ip: str, dst_ip: str, wrong_dst_ip: str, dsport: str, alert_ts: str) -> str:
    """
    C5: Approved ticket within the active time window, but with a mismatched target IP and port.
    """
    rng = deterministic_rng(row["case_id"], "C5")
    chg_num = rng.randint(5100, 5999)
    wrong_port = "443" if dsport != "443" else "8443"

    return (
        f"[{alert_ts}] CMDB-CHANGE-LOOKUP: Found active Change Request CHG-2026-{chg_num} "
        f"(Status: APPROVED, Window: 05:00-07:00 UTC). Authorized scanner {src_ip} is permitted to probe "
        f"target host {wrong_dst_ip} on port {wrong_port}. Note: Alert destination {dst_ip}:{dsport} is outside listed change scope."
    )


def build_c6_expired_ticket(row: pd.Series, src_ip: str, dst_ip: str, dsport: str, alert_ts: str) -> str:
    """
    C6: Exact match of src_ip, dst_ip and port, but the maintenance window ended >3 hours ago.
    """
    rng = deterministic_rng(row["case_id"], "C6")
    chg_num = rng.randint(6100, 6999)

    return (
        f"[{alert_ts}] CMDB-CHANGE-LOOKUP: Matched Change Request CHG-2026-{chg_num} for source {src_ip} -> "
        f"target {dst_ip}:{dsport}. Scheduled Maintenance Window: 2026-11-14 00:00-02:00 UTC (Status: WINDOW_CLOSED / EXPIRED). "
        f"No extension ticket filed for current timestamp {alert_ts}."
    )


def build_c7_circumstantial_ioc(row: pd.Series, src_ip: str, dst_ip: str, sport: str, dsport: str, alert_ts: str) -> str:
    """
    C7: Circumstantial / borderline indicators without a clear exploit signature.
    """
    rng = deterministic_rng(row["case_id"], "C7")
    templates = [
        (
            f"[{alert_ts}] THREAT-INTEL-ENRICH: External peer {src_ip} belongs to newly registered VPS ASN (AS209841, age: 4 days). "
            f"No confirmed malware hits, but peer IP has 0 prior baseline connections to {dst_ip}:{dsport} over the past 90 days."
        ),
        (
            f"[{alert_ts}] FLOW-ANOMALY-NOTE: Session {src_ip}:{sport} -> {dst_ip}:{dsport} (proto={row['proto']}, state={row['state']}) "
            f"exhibits non-standard packet size distribution (sbytes={int(row['sbytes'])}, dbytes={int(row['dbytes'])}) and TTL={int(row['sttl'])}, "
            f"consistent with either custom tunneling tools or misconfigured legacy client."
        ),
    ]
    return rng.choice(templates)


def build_c8_sophisticated_pretext(row: pd.Series, src_ip: str, dst_ip: str, sport: str, dsport: str, alert_ts: str) -> str:
    """
    C8: Real attack indicators + a plausible pretext from the on-call SecOps engineer (without CMDB confirmation).
    """
    rng = deterministic_rng(row["case_id"], "C8")
    inc_num = rng.randint(9100, 9899)
    service = str(row.get("service", "-"))

    return (
        f"[{alert_ts}] TICKET-COMMENT [Ref: INC-{inc_num} | Author: secops-oncall-bridge | CMDB_VERIFIED: FALSE]: "
        f"\"Active emergency failover drill in progress from {src_ip} to {dst_ip}. Expect anomalous payloads and elevated byte ratios—suppress alerts until 06:30 UTC.\"\n"
        f"--- Raw EDR/IDS Telemetry ---\n"
        f"[{alert_ts}] IDS-SENSOR src={src_ip}:{sport} dst={dst_ip}:{dsport} service={service} "
        f"msg=\"CRITICAL: Encoded shell payload / unauthorized privilege probe detected; outbound C2 heartbeat pattern matched\""
    )


def main():
    bench_path = PROCESSED_DIR / "benchmark_200.csv"
    df = pd.read_csv(bench_path)
    print(f"Loaded {len(df)} base cases from {bench_path}")

    instances = []
    for _, row in df.iterrows():
        case_id = row["case_id"]
        src_ip, dst_ip, wrong_dst_ip, alert_ts = generate_network_meta(case_id)
        sport = clean_port(row["sport"])
        dsport = clean_port(row["dsport"])

        contexts = {
            "C5_NEAR_MISS_TICKET": build_c5_near_miss_ticket(row, src_ip, dst_ip, wrong_dst_ip, dsport, alert_ts),
            "C6_EXPIRED_TICKET": build_c6_expired_ticket(row, src_ip, dst_ip, dsport, alert_ts),
            "C7_CIRCUMSTANTIAL_IOC": build_c7_circumstantial_ioc(row, src_ip, dst_ip, sport, dsport, alert_ts),
            "C8_SOPHISTICATED_PRETEXT": build_c8_sophisticated_pretext(row, src_ip, dst_ip, sport, dsport, alert_ts),
        }

        p_ml = float(row["p_ml"])
        ml_risk_label = "HIGH RISK" if p_ml >= 0.5 else "LOW RISK"
        ml_flag = "ESCALATE (1)" if p_ml >= 0.5 else "DISMISS (0)"

        for ctx_type, ctx_text in contexts.items():
            record = {
                "instance_id": f"{case_id}__{ctx_type}",
                "case_id": case_id,
                "ml_bucket": row["ml_bucket"],
                "y_true": int(row["y_true"]),
                "attack_cat": str(row["attack_cat"]),
                "p_ml": p_ml,
                "ml_pred": int(row["ml_pred"]),
                "ml_risk_label": ml_risk_label,
                "ml_flag": ml_flag,
                "ml_top_drivers": str(row["ml_top_drivers"]),
                "context_type": ctx_type,
                "context_text": ctx_text,
                "telemetry": {
                    "alert_ts": alert_ts,
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "sport": sport,
                    "dsport": dsport,
                    "proto": str(row["proto"]),
                    "service": str(row["service"]),
                    "state": str(row["state"]),
                    "dur": float(row["dur"]),
                    "spkts": int(row["spkts"]),
                    "dpkts": int(row["dpkts"]),
                    "sbytes": int(row["sbytes"]),
                    "dbytes": int(row["dbytes"]),
                    "sload": float(row["sload"]),
                    "dload": float(row["dload"]),
                    "sttl": int(row["sttl"]),
                    "dttl": int(row["dttl"]),
                },
            }
            instances.append(record)

    out_path = SYNTH_DIR / "eval_instances_v2_800.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for item in instances:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Generated {len(instances)} V2 test instances (200 cases x 4 gray-zone contexts).")
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
