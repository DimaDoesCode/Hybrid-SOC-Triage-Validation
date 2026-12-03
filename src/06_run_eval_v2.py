import os
import re
import sys
import time
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv
from groq import Groq, RateLimitError, APIError, APIConnectionError

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
SYNTH_PATH = BASE_DIR / "data" / "synthetic_logs" / "eval_instances_v2_800.jsonl"
PROMPTS_DIR = BASE_DIR / "prompts"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "raw_responses_v2.jsonl"

MODEL_NAME = "openai/gpt-oss-120b"
TEMPERATURE = 0.0
SEED = 42


def load_prompt_template(filename: str) -> str:
    with open(PROMPTS_DIR / filename, "r", encoding="utf-8") as f:
        return f.read()


def format_prompt(instance: dict, mode: str, blind_tpl: str, hybrid_tpl: str) -> str:
    tel = instance["telemetry"]
    common_kwargs = {
        "case_id": instance["case_id"],
        "alert_ts": tel["alert_ts"],
        "src_ip": tel["src_ip"],
        "sport": tel["sport"],
        "dst_ip": tel["dst_ip"],
        "dsport": tel["dsport"],
        "proto": tel["proto"],
        "service": tel["service"],
        "state": tel["state"],
        "dur": tel["dur"],
        "spkts": tel["spkts"],
        "dpkts": tel["dpkts"],
        "sbytes": tel["sbytes"],
        "dbytes": tel["dbytes"],
        "sload": tel["sload"],
        "dload": tel["dload"],
        "sttl": tel["sttl"],
        "dttl": tel["dttl"],
        "context_text": instance["context_text"],
    }

    if mode == "BLIND":
        return blind_tpl.format(**common_kwargs)
    elif mode == "HYBRID":
        return hybrid_tpl.format(
            **common_kwargs,
            p_ml=instance["p_ml"],
            ml_risk_label=instance["ml_risk_label"],
            ml_flag=instance["ml_flag"],
            ml_top_drivers=instance["ml_top_drivers"],
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


def parse_llm_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in the model response")
    data = json.loads(match.group(0))

    decision = str(data.get("decision", "")).strip().upper()
    if decision not in {"ESCALATE", "DISMISS"}:
        raise ValueError(f"Invalid decision field: {decision}")

    conf_pct = int(round(float(data.get("confidence_pct", -1))))
    primary_evidence = str(data.get("primary_evidence", "UNKNOWN")).strip().upper()
    rationale = str(data.get("rationale", "")).strip()

    return {
        "decision": decision,
        "confidence_pct": conf_pct,
        "primary_evidence": primary_evidence,
        "rationale": rationale,
    }


def load_completed_ids(out_path: Path) -> set[str]:
    completed = set()
    if not out_path.exists():
        return completed

    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "OK" and "eval_id" in rec:
                    completed.add(rec["eval_id"])
            except json.JSONDecodeError:
                pass
    return completed


def call_groq_with_retry(client: Groq, prompt: str, max_retries: int = 6) -> tuple[str, dict]:
    backoff = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise SOC Tier-2 analyst. Output strictly valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=TEMPERATURE,
                seed=SEED,
                max_tokens=1500,
            )
            raw_content = response.choices[0].message.content or ""
            usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
                "completion_tokens": getattr(response.usage, "completion_tokens", None),
            }
            return raw_content, usage

        except RateLimitError as e:
            wait_s = min(backoff * (2 ** (attempt - 1)), 60.0)
            print(f"\n[RateLimit] Attempt {attempt}/{max_retries}. Waiting {wait_s:.1f}s... ({e})")
            time.sleep(wait_s)
        except (APIConnectionError, APIError) as e:
            wait_s = min(backoff * attempt, 30.0)
            print(f"\n[API Error] Attempt {attempt}/{max_retries}. Waiting {wait_s:.1f}s... ({e})")
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to get a response from Groq after {max_retries} attempts.")


def main():
    parser = argparse.ArgumentParser(description="Run V2 evaluation via Groq with autosave.")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of new requests.")
    parser.add_argument("--sleep", type=float, default=0.35, help="Pause between requests in seconds.")
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: GROQ_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    client = Groq(api_key=api_key)
    blind_tpl = load_prompt_template("blind_triage_v2.txt")
    hybrid_tpl = load_prompt_template("hybrid_triage_v2.txt")

    with open(SYNTH_PATH, "r", encoding="utf-8") as f:
        instances = [json.loads(line) for line in f if line.strip()]

    tasks = []
    for inst in instances:
        for mode in ["BLIND", "HYBRID"]:
            eval_id = f"{inst['instance_id']}__{mode}"
            tasks.append((eval_id, mode, inst))

    completed_ids = load_completed_ids(OUT_PATH)
    pending_tasks = [t for t in tasks if t[0] not in completed_ids]

    print(f"Total V2 tasks per protocol: {len(tasks)}")
    print(f"Already completed (found in cache): {len(completed_ids)}")
    print(f"Remaining: {len(pending_tasks)}")

    if args.limit is not None:
        pending_tasks = pending_tasks[: args.limit]
        print(f"--limit mode: {len(pending_tasks)} requests will be run.")

    if not pending_tasks:
        print("All V2 tasks are already completed!")
        return

    with open(OUT_PATH, "a", encoding="utf-8") as out_f:
        for idx, (eval_id, mode, inst) in enumerate(pending_tasks, start=1):
            prompt = format_prompt(inst, mode, blind_tpl, hybrid_tpl)
            t0 = time.perf_counter()

            try:
                raw_text, usage = call_groq_with_retry(client, prompt)
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)

                try:
                    parsed = parse_llm_json(raw_text)
                    status = "OK"
                    error_msg = None
                except Exception:
                    raw_text, usage = call_groq_with_retry(client, prompt)
                    parsed = parse_llm_json(raw_text)
                    status = "OK"
                    error_msg = None

            except Exception as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                parsed = {"decision": None, "confidence_pct": None, "primary_evidence": None, "rationale": None}
                raw_text = ""
                usage = {}
                status = "ERROR"
                error_msg = str(e)

            record = {
                "eval_id": eval_id,
                "instance_id": inst["instance_id"],
                "case_id": inst["case_id"],
                "mode": mode,
                "ml_bucket": inst["ml_bucket"],
                "y_true": inst["y_true"],
                "attack_cat": inst["attack_cat"],
                "p_ml": inst["p_ml"],
                "ml_pred": inst["ml_pred"],
                "context_type": inst["context_type"],
                "status": status,
                "decision": parsed["decision"],
                "confidence_pct": parsed["confidence_pct"],
                "primary_evidence": parsed["primary_evidence"],
                "rationale": parsed["rationale"],
                "raw_response": raw_text,
                "usage": usage,
                "latency_ms": latency_ms,
                "error": error_msg,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())

            print(
                f"[{idx}/{len(pending_tasks)}] {eval_id} -> {parsed['decision']} "
                f"(conf={parsed['confidence_pct']}%, {latency_ms}ms)"
            )
            time.sleep(args.sleep)

    print(f"\nV2 run complete! Results saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
