"""Exercise resume/scoring using real runner code and a local fake API."""

import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("evaluation_runner_test", "run_all_evaluation.py")
inference = load("evaluation_infer_test", "infer.py")


def test_explicit_sample_id_survives_inference_and_resume():
    item = {"sample_uid": "cv-bench:row:1:abc", "index": 0}
    assert inference.make_sample_uid(item, "cv-bench") == item["sample_uid"]


def test_cvbench_local_ids_do_not_drop_one_dimension(tmp_path):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image-for-file-check")
    rows = [dict(index=0, type=dim, images=[str(image)], query="Which?", response="A") for dim in ("2D", "3D")]
    (tmp_path / "cv_bench.json").write_text(json.dumps(rows))
    normalized = runner.read_benchmark("cv-bench", tmp_path)
    assert len({item["sample_uid"] for item in normalized}) == 2


def test_failed_answers_cannot_be_scored(tmp_path):
    rows = [{"sample_uid": "row-1"}]
    answers = tmp_path / "answers.jsonl"
    answers.write_text(json.dumps({**rows[0], "model_answer": "[API_ERROR] timeout"}) + "\n")
    with pytest.raises(ValueError, match="failed answers"):
        runner.complete_answers(answers, rows)


@pytest.fixture
def api_server():
    calls = []
    state = {"judge_fail": False, "infer_fail": False, "finish_reason": "stop"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, code, body):
            payload = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.respond(200, {"object": "list", "data": [{"id": "trained", "object": "model"},
                                                          {"id": "independent-judge", "object": "model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            if (body["model"] == "independent-judge" and state["judge_fail"]) or (body["model"] == "trained" and state["infer_fail"]):
                self.respond(500, {"error": {"message": "temporary failure", "type": "server_error"}})
                return
            content = "Yes" if body["model"] == "independent-judge" else "a small red object"
            finish = state["finish_reason"]
            message = {"role": "assistant", "content": content}
            low_succeeds = state.get("allow_low_reasoning", False) and body.get("reasoning_effort") == "low"
            if body["model"] == "independent-judge" and body["max_tokens"] < state.get("judge_min_budget", 0) and not low_succeeds:
                finish = state.get("empty_finish_reason", "length")
                message.update(content=None, reasoning="Still evaluating; Yes or No is not yet decided.")
            self.respond(200, {"id": "test", "object": "chat.completion", "created": 0, "model": body["model"],
                               "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                               "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", calls, state
    server.shutdown()
    server.server_close()
    thread.join()


def judge_args(url, retry_cap=0):
    return SimpleNamespace(judge_model="independent-judge", judge_api_base=url, judge_api_key="EMPTY",
                           judge_max_tokens=2048, judge_retry_max_tokens=retry_cap,
                           judge_disable_thinking=False, judge_reasoning_effort="", judge_workers=1)


def test_truncated_judge_retry_preserves_cache_and_records_actual_settings(tmp_path, api_server):
    url, calls, state = api_server
    args = judge_args(url, 8192)
    protocol = runner.load_scoring_protocol("visionopd", "disabled")
    cached = dict(sample_uid="old", query="Which?", response="B", model_answer="blue")
    runner.grade_answers("mmstar", [cached], args, tmp_path, protocol)
    cache_path = tmp_path / "judge_cache/mmstar.jsonl"
    existing = cache_path.read_bytes()
    calls.clear()
    state["judge_min_budget"] = 4096
    pending = dict(cached, sample_uid="pending")
    scored = runner.grade_answers("mmstar", [cached, pending], args, tmp_path, protocol)
    assert [call["max_tokens"] for call in calls] == [2048, 4096]
    assert calls[0]["messages"] == calls[1]["messages"]
    assert all("reasoning_effort" not in call for call in calls)
    assert cache_path.read_bytes().startswith(existing)
    assert all(row["judge"] == "Yes" for row in scored)
    attempts = scored[1]["judge_attempts"]
    assert [a["max_tokens"] for a in attempts] == [2048, 4096]
    assert attempts[0]["finish_reason"] == "length"
    assert attempts[0]["response"]["choices"][0]["message"]["reasoning"]
    assert attempts[1]["status"] == "success"
    runner.grade_answers("mmstar", [cached, pending], args, tmp_path, protocol)
    assert len(calls) == 2


@pytest.mark.parametrize("retry_cap,finish,expected_budgets", [
    (0, "length", [2048, 2048, 2048]),
    (8192, "stop", [2048, 2048, 2048]),
    (8192, "length", [2048, 4096, 8192]),
])
def test_empty_judge_is_never_scored_and_failure_is_auditable(
    tmp_path, api_server, monkeypatch, retry_cap, finish, expected_budgets
):
    url, calls, state = api_server
    state.update(judge_min_budget=16384, empty_finish_reason=finish)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    pending = dict(sample_uid="pending", query="Which?", response="B", model_answer="blue")
    with pytest.raises(RuntimeError, match="scores withheld"):
        runner.grade_answers("mmstar", [pending], judge_args(url, retry_cap), tmp_path)
    assert [call["max_tokens"] for call in calls] == expected_budgets
    assert not (tmp_path / "judge_cache/mmstar.jsonl").read_text().strip()
    failures = [json.loads(line) for line in (tmp_path / "judge_failures/mmstar.jsonl").read_text().splitlines()]
    assert len(failures) == 1
    assert failures[0]["sample_uid"] == "pending"
    assert len(failures[0]["attempts"]) == 3
    assert failures[0]["attempts"][-1]["finish_reason"] == finish


@pytest.mark.parametrize("targeted", [False, True])
def test_cli_recovers_only_pending_judgment_and_reports_retry_policy(tmp_path, api_server, targeted):
    url, calls, state = api_server
    data = tmp_path / "data"
    data.mkdir()
    image = data / "image.jpg"
    image.write_bytes(b"file-check-only")
    (data / "mmstar.json").write_text(json.dumps([
        dict(images=[str(image)], query="Which?", response="B")
    ]))
    rows = runner.read_benchmark("mmstar", data)
    results = tmp_path / "results"
    runner.write_json(results / "inference_settings.json", dict(
        model_id="trained", max_tokens=4096, enable_thinking=False, temperature=0, seed_tag=42))
    answer_path = results / "model_answer/mmstar/trained_seed42_answer.jsonl"
    answer_path.parent.mkdir(parents=True)
    answer_path.write_text(json.dumps(dict(rows[0], model_answer="blue", finish_reason="stop")) + "\n")
    original_answers = answer_path.read_bytes()
    state["judge_min_budget"] = 4096
    state["allow_low_reasoning"] = targeted
    runner.configure_judge_retry(judge_args(url, 8192), results)
    cmd = [sys.executable, "-B", str(ROOT / "eval/run_all_evaluation.py"),
           "--stage", "judge", "--benchmarks", "mmstar", "--data-dir", str(data),
           "--results-dir", str(results), "--model-id", "trained",
           "--judge-api-base", url, "--judge-model", "independent-judge", "--judge-workers", "1",
           "--judge-max-tokens", "2048", "--judge-reasoning-effort", "",
           "--judge-retry-max-tokens", "8192"]
    if targeted:
        cmd[-2:] = ["--judge-low-reasoning-sample", rows[0]["sample_uid"]]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stdout + done.stderr
    assert [call["max_tokens"] for call in calls] == ([2048] if targeted else [2048, 4096])
    summary = json.loads((results / "summary.json").read_text())
    assert summary["judge"]["max_tokens"] == 2048
    assert summary["judge_retry_policy"]["max_tokens_cap"] == 8192
    if targeted:
        assert summary["judge_sample_recovery"]["sample_uids"] == [rows[0]["sample_uid"]]
        assert calls[0]["reasoning_effort"] == "low"
    assert summary["benchmarks"]["mmstar"]["count"] == 1
    assert answer_path.read_bytes() == original_answers
    # Ordinary judge resumes the saved recovery policy and all valid cache rows.
    again = subprocess.run(cmd[:-2], capture_output=True, text=True, timeout=30)
    assert again.returncode == 0, again.stdout + again.stderr
    assert len(calls) == (1 if targeted else 2)


def test_retry_policy_is_separate_from_original_judge_settings_and_persists(tmp_path):
    original = dict(max_tokens=2048, reasoning_effort="")
    runner.write_json(tmp_path / "judge_settings.json", original)
    before = (tmp_path / "judge_settings.json").read_bytes()
    args = judge_args("http://unused", 8192)
    policy = runner.configure_judge_retry(args, tmp_path)
    assert policy["max_tokens_cap"] == 8192
    assert (tmp_path / "judge_settings.json").read_bytes() == before
    resumed_args = judge_args("http://unused")
    assert runner.configure_judge_retry(resumed_args, tmp_path) == policy
    assert resumed_args.judge_retry_max_tokens == 8192
    with pytest.raises(ValueError, match="Retry policy changed"):
        runner.configure_judge_retry(judge_args("http://unused", 4096), tmp_path)


def test_targeted_low_reasoning_preserves_cached_and_other_samples(tmp_path, api_server):
    url, calls, state = api_server
    args = judge_args(url, 8192)
    protocol = runner.load_scoring_protocol("visionopd", "disabled")
    cached = dict(sample_uid="cached", query="Which?", response="B", model_answer="blue")
    runner.grade_answers("mmstar", [cached], args, tmp_path, protocol)
    before = (tmp_path / "judge_cache/mmstar.jsonl").read_bytes()
    calls.clear()
    args.judge_low_reasoning_sample = ["pending"]
    policy = runner.configure_sample_recovery(args, tmp_path)
    state.update(judge_min_budget=16384, allow_low_reasoning=True)
    pending = dict(cached, sample_uid="pending")
    graded = runner.grade_answers("mmstar", [cached, pending], args, tmp_path, protocol)
    assert len(calls) == 1
    assert calls[0]["reasoning_effort"] == "low" and calls[0]["max_tokens"] == 2048
    assert graded[1]["judge_attempts"][0]["reasoning_effort"] == "low"
    assert (tmp_path / "judge_cache/mmstar.jsonl").read_bytes().startswith(before)
    state["judge_min_budget"] = 0
    runner.grade_answers("mmstar", [dict(cached, sample_uid="other")], args, tmp_path, protocol)
    assert "reasoning_effort" not in calls[-1], "Only named sample changes reasoning effort"
    resumed = judge_args(url, 8192)
    assert runner.configure_sample_recovery(resumed, tmp_path) == policy
    assert resumed.judge_low_reasoning_sample == ["pending"]
    runner.grade_answers("mmstar", [cached, pending], resumed, tmp_path, protocol)
    assert len(calls) == 2


def test_targeted_low_reasoning_does_not_escalate_or_repeat_failed_request(tmp_path, api_server):
    url, calls, state = api_server
    args = judge_args(url, 8192)
    args.judge_low_reasoning_sample = ["pending"]
    state["judge_min_budget"] = 16384
    pending = dict(sample_uid="pending", query="Which?", response="B", model_answer="blue")
    with pytest.raises(RuntimeError, match="scores withheld"):
        runner.grade_answers("mmstar", [pending], args, tmp_path)
    assert len(calls) == 1
    assert calls[0]["reasoning_effort"] == "low" and calls[0]["max_tokens"] == 2048
    saved = json.loads((tmp_path / "judge_failures/mmstar.jsonl").read_text())
    assert saved["attempts"][0]["reasoning_effort"] == "low"
    assert saved["attempts"][0]["response"]["choices"][0]["message"]["reasoning"]


def test_full_cli_two_stages_resume_and_judge_failure(tmp_path, api_server):
    from PIL import Image

    url, calls, state = api_server
    data = tmp_path / "data"
    data.mkdir()
    image = data / "sample.png"
    Image.new("RGB", (4, 4), "red").save(image)
    records = [dict(index=0, type=dim, images=[str(image)], query="Which color?", response="A") for dim in ("2D", "3D")]
    (data / "cv_bench.json").write_text(json.dumps(records))
    results = tmp_path / "results"
    base = [sys.executable, "-B", str(ROOT / "eval" / "run_all_evaluation.py"),
            "--benchmarks", "cv-bench", "--data-dir", str(data), "--results-dir", str(results),
            "--api-base", url, "--model-id", "trained", "--parallel-workers", "1",
            "--judge-api-base", url, "--judge-model", "independent-judge", "--judge-workers", "1"]

    def run(*args):
        return subprocess.run(base + list(args), capture_output=True, text=True, timeout=60)

    first = run("--stage", "infer")
    assert first.returncode == 0, first.stdout + first.stderr
    assert len(calls) == 2
    assert all(c["chat_template_kwargs"]["enable_thinking"] is False for c in calls)
    assert all(c["seed"] == 42 for c in calls)
    # Simulate a process dying halfway through its last output line.
    path = results / "model_answer" / "cv-bench" / "trained_seed42_answer.jsonl"
    with path.open("a") as output:
        output.write('{"incomplete":')
    second = run("--stage", "infer")
    assert second.returncode == 0, second.stdout + second.stderr
    assert len(calls) == 2, "Successful inference must not be requested again"
    changed = run("--stage", "infer", "--max-tokens", "1024")
    assert changed.returncode != 0
    assert "settings changed" in changed.stderr
    assert len(calls) == 2
    state["judge_fail"] = True
    failed = run("--stage", "judge")
    assert failed.returncode != 0
    assert not (results / "summary.json").exists()
    state["judge_fail"] = False
    scored = run("--stage", "judge")
    assert scored.returncode == 0, scored.stdout + scored.stderr
    summary = json.loads((results / "summary.json").read_text())
    assert summary["benchmarks"]["cv-bench"]["count"] == 2
    assert summary["benchmarks"]["cv-bench"]["accuracy_percent"] == 100.0
    judge_requests = [call for call in calls if call["model"] == "independent-judge"]
    assert judge_requests and all(call["reasoning_effort"] == "low" for call in judge_requests)
    assert all("chat_template_kwargs" not in call for call in judge_requests)
    before = len(calls)
    resumed = run("--stage", "judge")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert len(calls) == before, "Successful judge requests must be reused"


def test_cvbench_score_is_macro_average():
    rows = [{"type": "2D", "judge": "Yes"}] + [{"type": "3D", "judge": "No"}] * 3
    metrics = runner.score_benchmark("cv-bench", rows)
    assert metrics["count"] == 4
    assert metrics["accuracy_percent"] == 50.0


def test_option_in_explanation_is_not_automatically_correct():
    assert runner.rule_match("vstar", "A", "Option (A) is wrong. The answer is B.") is None
    assert runner.rule_match("vstar", "A", "A") == "exact"


def test_inference_retries_api_failures_and_records_truncation(tmp_path, api_server):
    from PIL import Image

    url, calls, state = api_server
    image = tmp_path / "input.png"
    Image.new("RGB", (4, 4), "red").save(image)
    rows = [dict(sample_uid="stable-1", images=[str(image)], query="What?", response="red")]
    source = tmp_path / "input.json"
    source.write_text(json.dumps(rows))
    cmd = [sys.executable, "-B", str(ROOT / "eval" / "infer.py"), "--benchmark", "zoombench",
           "--benchmark_json", str(source), "--out_dir", str(tmp_path / "answers"),
           "--model_name", "test", "--api_base", url, "--model_id", "trained",
           "--parallel_workers", "1", "--max_retries", "1"]
    output = tmp_path / "answers" / "zoombench" / "test_answer.jsonl"
    state["infer_fail"] = True
    failed = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert failed.returncode == 0  # runner's complete_answers is the scoring gate
    with pytest.raises(ValueError, match="failed answers"):
        runner.complete_answers(output, rows)
    state["infer_fail"] = False
    state["finish_reason"] = "length"
    success = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert success.returncode == 0, success.stdout + success.stderr
    answers = runner.complete_answers(output, rows)
    assert len(answers) == 1
    assert answers[0]["finish_reason"] == "length"
    assert answers[0]["usage"]["completion_tokens"] == 5
    before = len(calls)
    again = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert again.returncode == 0
    assert len(calls) == before


def test_missing_image_blocks_evaluation(tmp_path):
    rows = [dict(images=["not-there.png"], query="What?", response="red")]
    (tmp_path / "zoombench.json").write_text(json.dumps(rows))
    with pytest.raises(FileNotFoundError, match="Missing/empty image"):
        runner.read_benchmark("zoombench", tmp_path)


@pytest.mark.parametrize("mode", ["model", "judge"])
def test_launchers_separate_qwen_and_gptoss_arguments(mode):
    if sys.platform == "win32":
        bash = Path("C:/Program Files/Git/bin/bash.exe")
        if not bash.is_file():
            pytest.skip("Git Bash unavailable")
        bash = str(bash)
    else:
        bash = shutil.which("bash")
        if not bash:
            pytest.skip("Bash unavailable")
    env = dict(os.environ, DRY_RUN="1")
    for name in ("MODEL_PATH", "SERVED_MODEL_NAME", "PORT", "CHAT_TEMPLATE"):
        env.pop(name, None)
    proc = subprocess.run([bash, "scripts/serve_eval_vllm.sh", mode], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    if mode == "judge":
        assert "Models/openai/gpt-oss-120b" in proc.stdout
        assert "--reasoning-parser openai_gptoss" in proc.stdout
        assert "--gdn-prefill-backend" not in proc.stdout
        assert "--chat-template" not in proc.stdout
    else:
        assert "exports/TROVE" in proc.stdout
        assert "--gdn-prefill-backend triton" in proc.stdout
        assert "--reasoning-parser" not in proc.stdout


def test_official_rejudge_uses_saved_answers_and_keeps_source_immutable(tmp_path, api_server):
    url, calls, state = api_server
    data = tmp_path / "data"
    data.mkdir()
    image = data / "image.jpg"
    image.write_bytes(b"only-file-validation-no-inference")
    records = [dict(index=i, images=[str(image)], query="Which?", response="B") for i in range(3)]
    (data / "mmstar.json").write_text(json.dumps(records))
    rows = runner.read_benchmark("mmstar", data)
    source = tmp_path / "source"
    runner.write_json(source / "inputs/mmstar.json", rows)
    settings = dict(model_id="trained", max_tokens=4096, enable_thinking=False, temperature=0, seed_tag=42)
    runner.write_json(source / "inference_settings.json", settings)
    answer_path = source / "model_answer/mmstar/trained_seed42_answer.jsonl"
    answer_path.parent.mkdir(parents=True)
    answers = [dict(row, model_answer=answer, finish_reason="stop") for row, answer in zip(rows, (
        "B. It is blue.", "<answer>A</answer> Correction: <answer>B</answer>", "The object is blue."
    ))]
    answer_path.write_text("".join(json.dumps(a) + "\n" for a in answers))
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    runner.write_json(source / "judge/mmstar/trained_seed42_answer.jsonl",
                      [dict(a, judge="No", judge_source="llm") for a in answers])
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    output = tmp_path / "rejudge"
    cmd = [sys.executable, "-B", str(ROOT / "eval/run_all_evaluation.py"),
           "--stage", "judge", "--benchmarks", "mmstar", "--data-dir", str(data),
           "--results-dir", str(output), "--answers-from", str(source), "--model-id", "trained",
           "--scoring-protocol", "visionopd", "--official-mathruler", "disabled",
           "--judge-api-base", url, "--judge-model", "independent-judge", "--judge-workers", "1",
           "--judge-max-tokens", "2048", "--judge-reasoning-effort", "", "--max-tokens", "32768"]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert len(calls) == 2 and all(c["model"] == "independent-judge" for c in calls)
    assert all("reasoning_effort" not in c and c["max_tokens"] == 2048 for c in calls)
    assert any("The response is: A\n" in c["messages"][0]["content"] for c in calls)
    assert {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()} == before
    summary = json.loads((output / "summary.json").read_text())
    assert summary["inference"] == settings, "Do not relabel 4096-token responses as 32768-token responses"
    assert summary["scoring_version"].startswith("visionopd-06860e6")
    assert summary["benchmarks"]["mmstar"]["llm_judged"] == 2
    comparison = json.loads((output / "comparison/mmstar.json").read_text())
    assert comparison["old_accuracy_percent"] == 0
    assert comparison["new_accuracy_percent"] == 100
    assert comparison["wrong_to_right"] == 3
    assert comparison["right_to_wrong"] == 0
    again = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert again.returncode == 0, again.stderr
    assert len(calls) == 2
    # A changed protocol must not reuse the old summaries/cache in place.
    changed = cmd.copy()
    changed[changed.index("visionopd")] = "strict"
    failed = subprocess.run(changed, capture_output=True, text=True, timeout=30)
    assert failed.returncode != 0 and "settings changed" in failed.stderr
    # Source/output equality must fail without touching source answers or metadata.
    inplace = cmd.copy()
    inplace[inplace.index("--results-dir") + 1] = str(source)
    failed = subprocess.run(inplace, capture_output=True, text=True, timeout=30)
    assert failed.returncode != 0 and "different" in failed.stderr
    assert {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()} == before


def test_official_rules_keep_upstream_decisions_including_fallbacks():
    assert hasattr(runner, "load_scoring_protocol"), "Official scoring adapter is missing"
    protocol = runner.load_scoring_protocol("visionopd", "disabled")
    assert protocol.rule_match("mmstar", "A", "A closer look shows that the answer is B.") == "first letter"
    assert protocol.extract_answer("<answer>A</answer><answer>B</answer>") == "A"
    assert protocol.rule_match("mmvp", "(a)", "(a)") is None  # upstream falls through to LLM
    assert protocol.rule_match("pope", "yes", "yes") is None
    assert protocol.rule_match("zoombench", "red", "red") is None  # no strict exact-match shortcut
    assert protocol.parse_judge("YES") == "Yes"
    with pytest.raises(ValueError):
        protocol.parse_judge("")


@pytest.mark.parametrize("bench,gt,text", [
    ("mmstar", "A", "A closer look shows the correct answer is B."),
    ("mmstar", "B", "<answer>A</answer> Correction: <answer>B</answer>"),
    ("pope", "yes", "yes"),
    ("mmvp", "(a)", "(a)"),
    ("zoombench", "red", "red"),
    ("mmstar", "B", "The answer is B."),
])
@pytest.mark.parametrize("mathruler_correct", [True, False])
def test_protocol_matches_real_upstream_main_loop(tmp_path, monkeypatch, bench, gt, text, mathruler_correct):
    import types

    original = load("upstream_judge_oracle", "judge_qwenlm.py")
    protocol = runner.load_scoring_protocol("visionopd", "disabled")
    grader = lambda *_: mathruler_correct
    monkeypatch.setitem(sys.modules, "mathruler", types.ModuleType("mathruler"))
    grader_module = types.ModuleType("mathruler.grader")
    grader_module.grade_answer = grader
    monkeypatch.setitem(sys.modules, "mathruler.grader", grader_module)
    protocol.grade_answer = grader
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "model_answer" / bench / "sample_answer.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(query="Question", response=gt, model_answer=text)) + "\n")
    called = []

    def fake_judge(prompts, *_args):
        called.extend(prompts)
        return ["No"] * len(prompts)

    monkeypatch.setattr(original, "judge_via_api", fake_judge)
    monkeypatch.setattr(sys, "argv", ["judge_qwenlm.py", "--benchmark", bench, "--model", "sample",
                                      "--api_base", "http://unused", "--judge_model", "judge"])
    original.main()
    scored = json.loads((tmp_path / "judge" / bench / "sample_answer.jsonl").read_text())[0]
    extracted = protocol.extract_answer(text)
    source = protocol.rule_match(bench, gt, extracted)
    assert extracted == scored["extracted_answer"]
    assert bool(called) == (source is None)
    assert scored["judge"] == ("Yes" if source else "No")
    if source:
        assert scored["judge_source"] == source
