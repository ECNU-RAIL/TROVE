"""Evaluate the ten paper benchmarks with resumable inference and judging.

Examples (run from the project root):
  python3 eval/run_all_evaluation.py --check-only
  python3 eval/run_all_evaluation.py --stage infer
  JUDGE_API_BASE=http://localhost:8001/v1 JUDGE_MODEL=judge \
    python3 eval/run_all_evaluation.py --stage judge

No training or dataset download is performed. API failures stop scoring instead
of being silently counted as incorrect answers. Each run has isolated outputs.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
EVAL = PROJECT / "eval"
BENCHMARKS = {
    "vstar": "vstar.json",
    "zoombench": "zoombench.json",
    "hrbench-4k": "hr_bench_4k.json",
    "hrbench-8k": "hr_bench_8k.json",
    "mme-realworld": "MME_RealWorld.json",
    "mme-realworld-cn": "MME_RealWorld_CN.json",
    "mmvp": "mmvp.json",
    "cv-bench": "cv_bench.json",
    "mmstar": "mmstar.json",
    "pope": "POPE.json",
}

FINE_GRAINED = tuple(BENCHMARKS)[:6]
SCORING_VERSION = "strict-exact-then-independent-llm-v1"
# The semantic-equivalence prompt comes from the repository's judge_qwenlm.py.
PROMPT_TEMPLATE = (
    "Your task is to judge whether the response expresses the same meaning "
    "as the answer of a question.\n"
    "The question is: {question}\nThe answer is: {gt}\nThe response is: {response}\n"
    "Please check and compare them and then judge. "
    "If the response is correct, your output should be Yes. "
    "Otherwise, your output should be No. Directly give me your output."
)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_scoring_protocol(name, mathruler_mode="auto"):
    if name == "strict":
        return None
    path = EVAL / "official_scoring.py"
    spec = importlib.util.spec_from_file_location("visionopd_scoring_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OfficialProtocol(mathruler_mode)


def lock_settings(path, settings, message):
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != settings:
        raise ValueError(message)
    write_json(path, settings)


def saved_answer_source(source, destination, model_id, benches, data_dir):
    """Validate an immutable existing inference run before making any API calls."""
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Rejudge results must use a different, non-overlapping directory from source answers")
    settings = json.loads((source / "inference_settings.json").read_text(encoding="utf-8"))
    if settings.get("model_id") != model_id:
        raise ValueError("Source answers model_id differs from the requested model")
    manifest = {"source": str(source), "inference": settings, "benchmarks": {}}
    for bench in benches:
        rows = read_benchmark(bench, data_dir)
        source_rows = json.loads((source / "inputs" / BENCHMARKS[bench]).read_text(encoding="utf-8"))
        if source_rows != rows:
            raise ValueError(f"Source {bench} inputs differ from current benchmark inputs")
        path = source / "model_answer" / bench / "trained_seed42_answer.jsonl"
        answers = complete_answers(path, rows)
        for row, answer in zip(rows, answers):
            if any(answer.get(key) != row.get(key) for key in ("query", "response", "images", "type", "category")):
                raise ValueError(f"Source {bench} answer metadata differs from benchmark inputs")
        manifest["benchmarks"][bench] = {"inputs": digest(rows), "answers": digest(answers)}
    lock_settings(destination / "source_answers.json", manifest,
                  "Source answers/settings changed; use a different --results-dir")
    return source, settings


def resolve_image(raw, data_dir):
    path = Path(raw)
    candidates = [path] if path.is_absolute() else [PROJECT / path, data_dir / path]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return str(candidate.resolve())
    raise FileNotFoundError(f"Missing/empty image: {raw}; checked {candidates}")


def read_benchmark(bench, data_dir):
    path = data_dir / BENCHMARKS[bench]
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Empty/invalid benchmark: {path}")
    normalized = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not row.get("images"):
            raise ValueError(f"Missing images at {bench} row {index}")
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise ValueError(f"Missing query at {bench} row {index}")
        if not isinstance(row.get("response"), str) or not row["response"].strip():
            raise ValueError(f"Missing reference answer at {bench} row {index}")
        item = dict(row)
        item["images"] = [resolve_image(raw, data_dir) for raw in row["images"]]
        # CV-Bench 2D and 3D can reuse index/question_id values. Give every
        # benchmark row its own stable identity for infer.py's resume handling.
        item["sample_uid"] = f"{bench}:row:{index}:{digest(row)[:16]}"
        normalized.append(item)
    return normalized


def extract_answer(raw):
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[-1].strip()
    matches = re.findall(r"<answer>(.*?)</answer>", raw, flags=re.S)
    return matches[-1].strip() if matches else raw.strip()


def rule_match(bench, gt, answer):
    """Only whole-answer matches bypass the independent semantic judge."""
    normalize = lambda text: " ".join(text.strip().split()).casefold()
    if normalize(gt) == normalize(answer):
        return "exact"
    if bench in ("vstar", "hrbench-4k", "hrbench-8k", "mme-realworld",
                 "mme-realworld-cn", "mmstar", "cv-bench", "mmvp"):
        pattern = r"(?:answer\s*:\s*)?[\(\[]?([a-f])[\)\].]?"
        target = re.fullmatch(pattern, gt.strip(), flags=re.I)
        predicted = re.fullmatch(pattern, answer.strip(), flags=re.I)
        if target and predicted and target[1].lower() == predicted[1].lower():
            return "option_exact"
    return None


def score_benchmark(bench, rows):
    if not rows or any(row.get("judge") not in ("Yes", "No") for row in rows):
        raise ValueError("Scores require valid Yes/No verdicts for every sample")
    correct = sum(row["judge"] == "Yes" for row in rows)
    accuracy = 100 * correct / len(rows)
    metrics = {"count": len(rows), "correct": correct, "micro_accuracy_percent": accuracy}
    if bench == "cv-bench":
        if any(row.get("type") not in ("2D", "3D") for row in rows):
            raise ValueError("CV-Bench has missing/unknown dimension labels")
        dimension_scores = {}
        for dim in ("2D", "3D"):
            group = [row for row in rows if row.get("type") == dim]
            if not group:
                raise ValueError(f"CV-Bench is missing {dim}")
            dimension_scores[dim] = 100 * sum(row["judge"] == "Yes" for row in group) / len(group)
        accuracy = sum(dimension_scores.values()) / 2
        metrics["dimension_accuracy_percent"] = dimension_scores
    metrics["accuracy_percent"] = accuracy
    metrics["truncated_answers"] = sum(row.get("finish_reason") == "length" for row in rows)
    metrics["llm_judged"] = sum(row.get("judge_source") == "llm" for row in rows)
    return metrics


def compare_saved_verdicts(bench, source, graded, run_dir):
    path = source / "judge" / bench / "trained_seed42_answer.jsonl"
    if not path.is_file():
        return None
    previous = json.loads(path.read_text(encoding="utf-8"))
    old_by_id = {row["sample_uid"]: row for row in previous}
    if len(old_by_id) != len(previous) or set(old_by_id) != {row["sample_uid"] for row in graded}:
        raise ValueError(f"Old {bench} verdict IDs do not match the rejudged answers")
    changes = []
    for new in graded:
        old = old_by_id[new["sample_uid"]]
        if any(old.get(key) != new.get(key) for key in ("model_answer", "query", "response")):
            raise ValueError(f"Old {bench} verdicts refer to different answers")
        if old["judge"] != new["judge"]:
            changes.append({"sample_uid": new["sample_uid"], "query": new["query"],
                            "reference": new["response"], "model_answer": new["model_answer"],
                            "finish_reason": new.get("finish_reason"),
                            "old_judge": old["judge"], "new_judge": new["judge"],
                            "old_source": old.get("judge_source"), "new_source": new.get("judge_source"),
                            "old_extracted": old.get("extracted_answer"), "new_extracted": new.get("extracted_answer")})
    old_score = score_benchmark(bench, previous)["accuracy_percent"]
    new_score = score_benchmark(bench, graded)["accuracy_percent"]
    comparison = {"benchmark": bench, "count": len(graded), "old_accuracy_percent": old_score,
                  "new_accuracy_percent": new_score, "delta_percentage_points": new_score - old_score,
                  "wrong_to_right": sum(row["old_judge"] == "No" for row in changes),
                  "right_to_wrong": sum(row["old_judge"] == "Yes" for row in changes),
                  "changes": changes}
    write_json(run_dir / "comparison" / f"{bench}.json", comparison)
    return {key: value for key, value in comparison.items() if key != "changes"}


def require_endpoint(url, key, model, strict=True):
    from openai import APIStatusError, OpenAI

    try:
        with OpenAI(base_url=url, api_key=key, timeout=30) as client:
            available = {item.id for item in client.models.list().data}
    except APIStatusError as exc:
        if not strict and exc.status_code in (404, 405):
            print("Judge API does not expose /models; will validate through scoring requests", flush=True)
            return
        raise
    if model not in available:
        if strict:
            raise ValueError(f"Model {model!r} not advertised by {url}; models={sorted(available)}")
        print(f"Judge model {model!r} is not listed; provider aliases will be validated through requests", flush=True)


def complete_answers(path, rows):
    records = {}
    if not path.is_file():
        raise FileNotFoundError(f"No inference output: {path}. Run --stage infer first.")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            records[item.get("sample_uid")] = item
    expected = {row["sample_uid"] for row in rows}
    if set(records) != expected:
        raise ValueError(f"Answer IDs do not match data: expected {len(expected)}, got {len(records)}: {path}")
    bad = []
    ordered = []
    for row in rows:
        item = records[row["sample_uid"]]
        answer = item.get("model_answer")
        if not isinstance(answer, str) or not answer.strip() or answer.lstrip().startswith(("[API_ERROR]", "[FUTURE_ERROR]")):
            bad.append(row["sample_uid"])
        ordered.append(item)
    if bad:
        raise ValueError(f"{len(bad)} empty/failed answers in {path}; rerun --stage infer to retry them.")
    return ordered


def configure_judge_retry(args, run_dir):
    """Persist an opt-in recovery policy without relabeling original judgments."""
    path = run_dir / "judge_retry_policy.json"
    cap = args.judge_retry_max_tokens
    if path.exists() and not cap:
        cap = json.loads(path.read_text(encoding="utf-8"))["max_tokens_cap"]
    if not cap:
        return None
    if cap < args.judge_max_tokens:
        raise ValueError("Judge retry cap must be at least --judge-max-tokens")
    policy = {"version": "length-retry-v1", "base_max_tokens": args.judge_max_tokens,
              "max_tokens_cap": cap, "max_attempts": 3,
              "trigger": "invalid_final_answer_and_finish_reason_length",
              "budget_multiplier": 2, "extended_timeout_seconds": 1200}
    lock_settings(path, policy, "Retry policy changed; use a different results directory")
    args.judge_retry_max_tokens = cap
    print(f"Judge recovery: cached verdicts reused; invalid length-truncated requests may retry "
          f"up to {cap} tokens. Policy: {path}", flush=True)
    return policy


class JudgeRequestError(RuntimeError):
    def __init__(self, message, attempts):
        super().__init__(message)
        self.attempts = attempts


def configure_sample_recovery(args, run_dir):
    """Record a reasoning override for explicitly named, still-uncached samples."""
    path = run_dir / "judge_sample_recovery.json"
    samples = getattr(args, "judge_low_reasoning_sample", [])
    if path.exists() and not samples:
        samples = json.loads(path.read_text(encoding="utf-8"))["sample_uids"]
    if not samples:
        return None
    policy = {"version": "targeted-low-reasoning-v1", "sample_uids": sorted(set(samples)),
              "reasoning_effort": "low", "max_tokens": args.judge_max_tokens,
              "max_attempts": 1, "timeout_seconds": 300,
              "reuse_successful_cache": True}
    lock_settings(path, policy, "Sample recovery policy changed; use a different results directory")
    args.judge_low_reasoning_sample = policy["sample_uids"]
    print(f"Judge targeted recovery: {policy['sample_uids']}; reasoning_effort=low; "
          f"max_tokens={args.judge_max_tokens}; one attempt, no budget escalation. "
          f"Policy: {path}", flush=True)
    return policy


def grade_answers(bench, answers, args, run_dir, protocol=None):
    from openai import OpenAI

    cache_path = run_dir / "judge_cache" / f"{bench}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    damaged = False
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                if entry.get("judge") in ("Yes", "No"):
                    cache[entry["input_hash"]] = entry
            except (ValueError, KeyError):
                # A process interruption can leave an incomplete last line.
                damaged = True
    if damaged:
        temp = cache_path.with_suffix(".jsonl.tmp")
        with temp.open("w", encoding="utf-8") as output:
            for entry in cache.values():
                output.write(json.dumps(entry, ensure_ascii=False) + "\n")
        temp.replace(cache_path)

    def run_one(item):
        key = digest({"item": item, "judge_model": args.judge_model, "judge_url": args.judge_api_base,
                      "judge_max_tokens": args.judge_max_tokens, "disable_thinking": args.judge_disable_thinking,
                      "scoring_version": protocol.version if protocol else SCORING_VERSION,
                      "reasoning_effort": args.judge_reasoning_effort})
        if key in cache:
            return cache[key]
        extracted = (protocol.extract_answer if protocol else extract_answer)(item["model_answer"])
        gt = item["response"]
        source = (protocol.rule_match if protocol else rule_match)(bench, gt, extracted)
        verdict = "Yes" if source else None
        judge_raw = None
        judge_usage = None
        judge_attempts = []
        if verdict is None:
            prompt = PROMPT_TEMPLATE.format(
                gt=gt, response=extracted, question=item["query"].replace("<image>", "")
            )
            last_error = None
            budget = args.judge_max_tokens
            targeted = item["sample_uid"] in getattr(args, "judge_low_reasoning_sample", [])
            effort = "low" if targeted else args.judge_reasoning_effort
            max_attempts = 1 if targeted else 3
            retry_cap = 0 if targeted else getattr(args, "judge_retry_max_tokens", 0)
            if targeted:
                print(f"Judge targeted request: {item['sample_uid']}; reasoning_effort=low; "
                      f"max_tokens={budget}", flush=True)
            with OpenAI(base_url=args.judge_api_base, api_key=args.judge_api_key,
                        timeout=600, max_retries=0) as client:
                for attempt in range(max_attempts):
                    timeout = 300 if targeted else (1200 if budget > args.judge_max_tokens else 600)
                    details = {"attempt": attempt + 1, "max_tokens": budget,
                               "reasoning_effort": effort,
                               "timeout_seconds": timeout, "status": "failed"}
                    judge_attempts.append(details)
                    response_data = None
                    try:
                        extra = {}
                        if effort:
                            extra["reasoning_effort"] = effort
                        if args.judge_disable_thinking:
                            extra["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                        response = client.chat.completions.create(
                            model=args.judge_model, messages=[{"role": "user", "content": prompt}],
                            temperature=0, max_tokens=budget, timeout=timeout, **extra,
                        )
                        response_data = response.model_dump()
                        text = (response.choices[0].message.content or "").strip()
                        message_data = response_data["choices"][0]["message"]
                        reasoning = message_data.get("reasoning") or message_data.get("reasoning_content") or ""
                        details.update(finish_reason=response.choices[0].finish_reason,
                                       content_chars=len(text), reasoning_chars=len(reasoning),
                                       usage=response_data.get("usage"))
                        if protocol:
                            verdict = protocol.parse_judge(text)
                        else:
                            if "</think>" in text:
                                text = text.rsplit("</think>", 1)[-1].strip()
                            value = text.strip().strip(".* \n").lower()
                            if value not in ("yes", "no"):
                                raise ValueError(f"Judge did not return Yes/No: {text[:160]!r}")
                            verdict = value.title()
                        source = "llm"
                        judge_raw = text
                        judge_usage = response.usage.model_dump() if response.usage else None
                        details["status"] = "success"
                        break
                    except Exception as exc:
                        last_error = exc
                        details["error"] = str(exc)
                        if response_data is not None:
                            # Preserve the failed final/reasoning channels for diagnosis.
                            # Reasoning text is never interpreted as a judge verdict.
                            details["response"] = response_data
                        next_budget = budget
                        if details.get("finish_reason") == "length" and retry_cap > budget:
                            next_budget = min(budget * 2, retry_cap)
                        print(f"Judge attempt {attempt + 1}/{max_attempts} failed: {item['sample_uid']}; "
                              f"finish_reason={details.get('finish_reason', 'no_response')}; "
                              f"content_chars={details.get('content_chars', 0)}; "
                              f"reasoning_chars={details.get('reasoning_chars', 0)}; "
                              f"max_tokens={budget}; error={exc}", file=sys.stderr, flush=True)
                        if attempt < max_attempts - 1:
                            if next_budget != budget:
                                print(f"Judge length recovery: {item['sample_uid']}; "
                                      f"max_tokens={budget}->{next_budget}", flush=True)
                            budget = next_budget
                            time.sleep(2 ** attempt)
            if verdict is None:
                raise JudgeRequestError(f"Judge failed for {item['sample_uid']}: {last_error}", judge_attempts)
        return {**item, "input_hash": key, "extracted_answer": extracted,
                "judge": verdict, "judge_source": source,
                "judge_raw_response": judge_raw, "judge_usage": judge_usage,
                "judge_attempts": judge_attempts}

    graded = {}
    failures = []
    with ThreadPoolExecutor(max_workers=args.judge_workers) as pool, cache_path.open("a", encoding="utf-8") as output:
        futures = {pool.submit(run_one, item): item["sample_uid"] for item in answers}
        for completed, future in enumerate(as_completed(futures), 1):
            uid = futures[future]
            try:
                item = future.result()
                graded[uid] = item
                if item["input_hash"] not in cache:
                    output.write(json.dumps(item, ensure_ascii=False) + "\n")
                    output.flush()
            except Exception as exc:
                failures.append((uid, str(exc)))
                failure_path = run_dir / "judge_failures" / f"{bench}.jsonl"
                failure_path.parent.mkdir(parents=True, exist_ok=True)
                with failure_path.open("a", encoding="utf-8") as diagnostics:
                    diagnostics.write(json.dumps({"sample_uid": uid, "error": str(exc),
                        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "judge_model": args.judge_model, "attempts": getattr(exc, "attempts", [])},
                        ensure_ascii=False) + "\n")
                print(f"Judge error: {uid}: {exc}", file=sys.stderr, flush=True)
            if completed % 100 == 0 or completed == len(answers):
                print(f"Judge {bench}: {completed}/{len(answers)}, failures={len(failures)}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} judge requests failed for {bench}; scores withheld. Rerun --stage judge.")
    return [graded[item["sample_uid"]] for item in answers]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--stage", choices=["infer", "judge", "all"], default="infer")
    parser.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    parser.add_argument("--data-dir", type=Path, default=EVAL)
    parser.add_argument("--results-dir", type=Path, default=EVAL / "results" / "TROVE")
    parser.add_argument("--api-base", default=os.getenv("API_BASE", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--model-id", default="TROVE")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--parallel-workers", type=int, default=8)
    parser.add_argument("--scoring-protocol", choices=["strict", "visionopd"], default="strict")
    parser.add_argument("--official-mathruler", choices=["auto", "required", "disabled"], default="auto")
    parser.add_argument("--answers-from", type=Path,
                        help="Read an existing inference run without modifying it; judge stage only")
    parser.add_argument("--judge-api-base", default=os.getenv("JUDGE_API_BASE"))
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL"))
    parser.add_argument("--judge-api-key", default=os.getenv("JUDGE_API_KEY", "EMPTY"))
    parser.add_argument("--judge-max-tokens", type=int, default=4096)
    parser.add_argument("--judge-retry-max-tokens", type=int, default=0,
                        help="Opt in to larger budgets only after an invalid length-truncated judge reply; "
                             "persisted separately, preserving successful cached verdicts")
    parser.add_argument("--judge-low-reasoning-sample", action="append", default=[], metavar="SAMPLE_UID",
                        help="Use low reasoning for this uncached sample only, once at the base token budget; "
                             "persist the override and reuse all successful judgments")
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--judge-disable-thinking", action="store_true",
                        help="Disable thinking for a local Qwen judge; omit for incompatible providers")
    parser.add_argument("--judge-reasoning-effort", choices=["", "low", "medium", "high"], default="low",
                        help="GPT-OSS reasoning effort; use an empty string for incompatible APIs")
    args = parser.parse_args()
    benches = [x.strip() for x in args.benchmarks.split(",") if x.strip()]
    if not benches or len(set(benches)) != len(benches) or any(x not in BENCHMARKS for x in benches):
        parser.error(f"Choose unique benchmarks from: {','.join(BENCHMARKS)}")
    if min(args.max_tokens, args.parallel_workers, args.judge_max_tokens, args.judge_workers) <= 0:
        parser.error("Token limits and worker counts must be positive")
    if args.judge_retry_max_tokens < 0 or 0 < args.judge_retry_max_tokens < args.judge_max_tokens:
        parser.error("--judge-retry-max-tokens must be zero or at least --judge-max-tokens")
    if args.answers_from is not None and args.stage != "judge":
        parser.error("--answers-from is allowed only with --stage judge")
    args.data_dir = args.data_dir.resolve()
    total = 0
    for bench in benches:
        rows = read_benchmark(bench, args.data_dir)
        print(f"READY {bench}: {len(rows)} records; image paths checked", flush=True)
        total += len(rows)
    print(f"Total: {total} questions (not unique images)", flush=True)
    if args.check_only:
        return

    protocol = load_scoring_protocol(args.scoring_protocol, args.official_mathruler)
    scoring_version = protocol.version if protocol else SCORING_VERSION
    run_dir = args.results_dir.resolve()
    settings = {"model_id": args.model_id, "max_tokens": args.max_tokens,
                "enable_thinking": False, "temperature": 0, "seed_tag": 42}
    answer_dir = run_dir
    if args.answers_from is not None:
        answer_dir, settings = saved_answer_source(args.answers_from, run_dir, args.model_id, benches, args.data_dir)
    elif (run_dir / "source_answers.json").exists():
        raise ValueError("This is a rejudge directory; supply --answers-from or choose a different results directory")
    lock_settings(run_dir / "inference_settings.json", settings,
                  "Inference settings changed; use a different --results-dir to avoid mixing outputs")
    retry_policy = None
    sample_recovery = None
    if args.stage != "infer":
        judge_settings = {"api_base": args.judge_api_base, "model": args.judge_model,
                          "max_tokens": args.judge_max_tokens, "disable_thinking": args.judge_disable_thinking,
                          "scoring_version": scoring_version, "reasoning_effort": args.judge_reasoning_effort}
        if protocol:
            judge_settings["protocol_details"] = protocol.metadata
        lock_settings(run_dir / "judge_settings.json", judge_settings,
                      "Judge settings changed; choose a new results directory to avoid mixing scores")
        retry_policy = configure_judge_retry(args, run_dir)
        sample_recovery = configure_sample_recovery(args, run_dir)

    if args.stage in ("judge", "all"):
        if not args.judge_api_base or not args.judge_model:
            parser.error("Set JUDGE_API_BASE and JUDGE_MODEL for the independent judge, or use --stage infer first")
        if (args.judge_api_base.rstrip("/"), args.judge_model) == (args.api_base.rstrip("/"), args.model_id):
            parser.error("Use an independent judge, not the evaluated model itself")
        require_endpoint(args.judge_api_base, args.judge_api_key, args.judge_model, strict=False)
    if args.stage in ("infer", "all"):
        require_endpoint(args.api_base, args.api_key, args.model_id)

    tag = "trained_seed42"
    summary = {"inference": settings, "scoring_version": scoring_version, "benchmarks": {}}
    if args.answers_from is not None:
        summary["answers_from"] = str(answer_dir)

    for bench in benches:
        rows = read_benchmark(bench, args.data_dir)
        data_path = run_dir / "inputs" / BENCHMARKS[bench]
        if data_path.exists() and json.loads(data_path.read_text(encoding="utf-8")) != rows:
            raise ValueError(f"{bench} data changed; use a different --results-dir")
        write_json(data_path, rows)
        if args.stage in ("infer", "all"):
            subprocess.run([
                sys.executable, str(EVAL / "infer.py"), "--benchmark", bench,
                "--benchmark_json", str(data_path), "--out_dir", "model_answer",
                "--model_name", tag, "--seed", "42", "--api_base", args.api_base,
                "--api_key", args.api_key, "--model_id", args.model_id,
                "--max_tokens", str(args.max_tokens), "--max_retries", "3",
                "--parallel_workers", str(args.parallel_workers), "--enable_thinking", "False",
            ], cwd=run_dir, check=True)
        answers = complete_answers(answer_dir / "model_answer" / bench / f"{tag}_answer.jsonl", rows)
        if args.answers_from is not None:
            manifest = json.loads((run_dir / "source_answers.json").read_text(encoding="utf-8"))
            if digest(answers) != manifest["benchmarks"][bench]["answers"]:
                raise ValueError(f"Source {bench} answers changed during rejudging; no score published")
        if args.stage in ("judge", "all"):
            graded = grade_answers(bench, answers, args, run_dir, protocol=protocol)
            if args.answers_from is not None:
                comparison = compare_saved_verdicts(bench, answer_dir, graded, run_dir)
                if comparison:
                    summary.setdefault("rejudge_comparison", {})[bench] = comparison
            judge_path = run_dir / "judge" / bench / f"{tag}_answer.jsonl"
            write_json(judge_path, graded)
            metrics = score_benchmark(bench, graded)
            summary["benchmarks"][bench] = metrics
            metrics_path = run_dir / "metrics" / f"{bench}.json"
            write_json(metrics_path, metrics)
            print(f"{bench}: {metrics['accuracy_percent']:.2f}% (n={metrics['count']}, "
                  f"length-truncated={metrics['truncated_answers']})", flush=True)
        else:
            truncated = sum(item.get("finish_reason") == "length" for item in answers)
            print(f"Inference verified {bench}: {len(answers)} answers, length-truncated={truncated}", flush=True)
    if args.stage != "infer":
        summary["judge"] = judge_settings
        if retry_policy:
            summary["judge_retry_policy"] = retry_policy
        if sample_recovery:
            summary["judge_sample_recovery"] = sample_recovery
        if all(bench in summary["benchmarks"] for bench in FINE_GRAINED):
            summary["fine_grained_macro_accuracy_percent"] = sum(
                summary["benchmarks"][bench]["accuracy_percent"] for bench in FINE_GRAINED
            ) / len(FINE_GRAINED)
        transfer = ("mmvp", "cv-bench", "mmstar", "pope")
        if all(bench in summary["benchmarks"] for bench in transfer):
            summary["ood_macro_accuracy_percent"] = sum(
                summary["benchmarks"][bench]["accuracy_percent"] for bench in transfer
            ) / len(transfer)
        write_json(run_dir / "summary.json", summary)
        text = "benchmark\tcount\taccuracy_percent\ttruncated_answers\n"
        for bench, metrics in summary["benchmarks"].items():
            text += f"{bench}\t{metrics['count']}\t{metrics['accuracy_percent']:.4f}\t{metrics['truncated_answers']}\n"
        (run_dir / "summary.tsv").write_text(text, encoding="utf-8")
        if summary.get("rejudge_comparison"):
            columns = ["benchmark", "count", "old_accuracy_percent", "new_accuracy_percent",
                       "delta_percentage_points", "wrong_to_right", "right_to_wrong"]
            lines = ["\t".join(columns)]
            for comparison in summary["rejudge_comparison"].values():
                lines.append("\t".join(str(comparison[column]) for column in columns))
            (run_dir / "rejudge_comparison.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Completed stage={args.stage}, benchmarks={len(benches)}. Results: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
