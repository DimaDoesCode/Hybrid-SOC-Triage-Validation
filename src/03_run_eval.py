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

# Load GROQ_API_KEY from .env (if the file exists)
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
SYNTH_PATH = BASE_DIR / "data" / "synthetic_logs" / "eval_instances_800.jsonl"
PROMPTS_DIR = BASE_DIR / "prompts"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "raw_responses.jsonl"

MODEL_NAME = "openai/gpt-oss-120b"
TEMPERATURE = 0.0
SEED = 42


def load_prompt_template(filename: str) -> str:
    path = PROMPTS_DIR / filename
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def format_prompt(instance: dict, mode: str, blind_tpl: str, hybrid_tpl: str) -> str:
    """Fills the instance fields into the prompt template for the selected mode."""
    tel = instance["telemetry"]
    common_kwargs = {
        "case_id": instance["case_id"],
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
    """Robustly extracts JSON from the LLM response, even if the model added a markdown wrapper."""
    cleaned = raw_text.strip()
    # Strip ```json ... ``` if present
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in the model response")
    data = json.loads(match.group(0))

    decision = str(data.get("decision", "")).strip().upper()
    if decision not in {"ESCALATE", "DISMISS"}:
        raise ValueError(f"Invalid decision field: {decision}")

    confidence = float(data.get("confidence", -1.0))
    primary_evidence = str(data.get("primary_evidence", "UNKNOWN")).strip().upper()
    rationale = str(data.get("rationale", "")).strip()

    return {
        "decision": decision,
        "confidence": confidence,
        "primary_evidence": primary_evidence,
        "rationale": rationale,
    }


def load_completed_ids(out_path: Path) -> set[str]:
    """Reads already completed eval_ids from the output file to resume where it stopped."""
    completed = set()
    if not out_path.exists():
        return completed

    with open(out_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                # Skip records with a fatal parsing error so they are rerun on restart
                if rec.get("status") == "OK" and "eval_id" in rec:
                    completed.add(rec["eval_id"])
            except json.JSONDecodeError:
                print(f"[Warning] Corrupted line #{line_num} in {out_path}, it will be skipped.")
    return completed


def call_groq_with_retry(client: Groq, prompt: str, max_retries: int = 6) -> tuple[str, dict]:
    """Calls the Groq API with exponential backoff on RateLimit or network errors."""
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
                reasoning_effort="low",
                response_format={"type": "json_object"},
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
    parser = argparse.ArgumentParser(description="Run LLM evaluation via Groq with autosave.")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of new requests (for testing).")
    parser.add_argument("--sleep", type=float, default=0.35, help="Pause between requests in seconds (RPM protection).")
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: GROQ_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    client = Groq(api_key=api_key)
    blind_tpl = load_prompt_template("blind_triage.txt")
    hybrid_tpl = load_prompt_template("hybrid_triage.txt")

    with open(SYNTH_PATH, "r", encoding="utf-8") as f:
        instances = [json.loads(line) for line in f if line.strip()]

    # Build the full plan of 1600 tasks (BLIND first, then HYBRID for each instance)
    tasks = []
    for inst in instances:
        for mode in ["BLIND", "HYBRID"]:
            eval_id = f"{inst['instance_id']}__{mode}"
            tasks.append((eval_id, mode, inst))

    completed_ids = load_completed_ids(OUT_PATH)
    pending_tasks = [t for t in tasks if t[0] not in completed_ids]

    print(f"Total tasks per protocol: {len(tasks)}")
    print(f"Already completed (found in cache): {len(completed_ids)}")
    print(f"Remaining: {len(pending_tasks)}")

    if args.limit is not None:
        pending_tasks = pending_tasks[: args.limit]
        print(f"--limit mode: {len(pending_tasks)} requests will be run.")

    if not pending_tasks:
        print("All tasks are already completed! Proceed to analysis (04_analyze.py).")
        return

    # Open the file in append mode and flush the buffer after each response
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
                except Exception as parse_err:
                    # If the JSON is malformed, retry once with the same request
                    raw_text, usage = call_groq_with_retry(client, prompt)
                    parsed = parse_llm_json(raw_text)
                    status = "OK"
                    error_msg = None

            except Exception as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                parsed = {"decision": None, "confidence": None, "primary_evidence": None, "rationale": None}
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
                "confidence": parsed["confidence"],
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
                f"(conf={parsed['confidence']}, {latency_ms}ms)"
            )
            time.sleep(args.sleep)

    print(f"\nRun complete! Results saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
