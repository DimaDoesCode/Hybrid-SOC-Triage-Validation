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

# Загружаем GROQ_API_KEY из .env (если файл есть)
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
    """Подставляет поля инстанса в шаблон промпта для выбранного режима."""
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
        raise ValueError(f"Неизвестный режим: {mode}")


def parse_llm_json(raw_text: str) -> dict:
    """Надёжно извлекает JSON из ответа LLM, даже если модель добавила markdown-обёртку."""
    cleaned = raw_text.strip()
    # Убираем ```json ... ``` если есть
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError("JSON-объект не найден в ответе модели")
    data = json.loads(match.group(0))

    decision = str(data.get("decision", "")).strip().upper()
    if decision not in {"ESCALATE", "DISMISS"}:
        raise ValueError(f"Некорректное поле decision: {decision}")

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
    """Читает уже выполненные eval_id из выходного файла для продолжения с места остановки."""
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
                # Пропускаем записи с фатальной ошибкой парсинга, чтобы перепрогнать их при перезапуске
                if rec.get("status") == "OK" and "eval_id" in rec:
                    completed.add(rec["eval_id"])
            except json.JSONDecodeError:
                print(f"[Предупреждение] Битая строка #{line_num} в {out_path}, будет пропущена.")
    return completed


def call_groq_with_retry(client: Groq, prompt: str, max_retries: int = 6) -> tuple[str, dict]:
    """Вызывает Groq API с экспоненциальной задержкой при RateLimit или сетевых сбоях."""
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
            print(f"\n[RateLimit] Попытка {attempt}/{max_retries}. Ждём {wait_s:.1f}с... ({e})")
            time.sleep(wait_s)
        except (APIConnectionError, APIError) as e:
            wait_s = min(backoff * attempt, 30.0)
            print(f"\n[API Error] Попытка {attempt}/{max_retries}. Ждём {wait_s:.1f}с... ({e})")
            time.sleep(wait_s)

    raise RuntimeError(f"Не удалось получить ответ от Groq после {max_retries} попыток.")


def main():
    parser = argparse.ArgumentParser(description="Запуск оценки LLM через Groq с автосохранением.")
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число новых запросов (для теста).")
    parser.add_argument("--sleep", type=float, default=0.35, help="Пауза между запросами в секундах (защита от RPM).")
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ОШИБКА: Не задана переменная окружения GROQ_API_KEY.", file=sys.stderr)
        sys.exit(1)

    client = Groq(api_key=api_key)
    blind_tpl = load_prompt_template("blind_triage.txt")
    hybrid_tpl = load_prompt_template("hybrid_triage.txt")

    with open(SYNTH_PATH, "r", encoding="utf-8") as f:
        instances = [json.loads(line) for line in f if line.strip()]

    # Формируем полный план из 1600 задач (сначала BLIND, затем HYBRID для каждого инстанса)
    tasks = []
    for inst in instances:
        for mode in ["BLIND", "HYBRID"]:
            eval_id = f"{inst['instance_id']}__{mode}"
            tasks.append((eval_id, mode, inst))

    completed_ids = load_completed_ids(OUT_PATH)
    pending_tasks = [t for t in tasks if t[0] not in completed_ids]

    print(f"Всего задач по протоколу: {len(tasks)}")
    print(f"Уже выполнено (найдено в кэше): {len(completed_ids)}")
    print(f"Осталось выполнить: {len(pending_tasks)}")

    if args.limit is not None:
        pending_tasks = pending_tasks[: args.limit]
        print(f"Режим --limit: будет выполнено {len(pending_tasks)} запросов.")

    if not pending_tasks:
        print("Все задачи уже выполнены! Переходите к анализу (04_analyze.py).")
        return

    # Открываем файл в режиме дозаписи (append) и сбрасываем буфер после каждого ответа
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
                    # Если JSON кривой, делаем одну повторную попытку с тем же запросом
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

    print(f"\nПрогон завершён! Результаты сохранены в {OUT_PATH}")


if __name__ == "__main__":
    main()
