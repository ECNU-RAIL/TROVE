"""Offline vocab setup must finish before vLLM can allocate GPU memory."""
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
VOCAB = Path(os.environ.get("HARMONY_VOCAB_DIR", ROOT / "eval/harmony_vocab")) / "o200k_base.tiktoken"


def helper():
    path = ROOT / "scripts/serve_gptoss_offline.py"
    assert path.is_file(), "Missing offline Harmony launcher"
    spec = importlib.util.spec_from_file_location("harmony_offline_setup", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_real_vocab_goes_into_harmony_cache_and_stale_env_is_replaced(tmp_path):
    shutil.copy2(VOCAB, tmp_path / VOCAB.name)
    mod = helper()
    env = mod.prepare_environment(tmp_path, {"TIKTOKEN_ENCODINGS_BASE": "/wrong", "PATH": "keep"})
    assert env["TIKTOKEN_ENCODINGS_BASE"] == str(tmp_path.resolve())
    assert env["PATH"] == "keep"
    key = hashlib.sha1(b"https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken").hexdigest()
    cache_file = Path(env["TIKTOKEN_RS_CACHE_DIR"]) / key
    assert cache_file.read_bytes() == VOCAB.read_bytes()
    cache_file.write_bytes(b"corrupted cache")
    mod.prepare_environment(tmp_path, env)
    assert cache_file.read_bytes() == VOCAB.read_bytes()


@pytest.mark.parametrize("content", [None, b"download failed"])
def test_missing_or_corrupt_vocab_stops_before_model_import(tmp_path, content):
    if content is not None:
        (tmp_path / VOCAB.name).write_bytes(content)
    with pytest.raises((FileNotFoundError, ValueError), match="o200k_base"):
        helper().prepare_environment(tmp_path, {})


def test_script_reports_missing_file_without_loading_vllm(tmp_path):
    mod = helper()
    result = subprocess.run([sys.executable, mod.__file__, "--vocab-dir", str(tmp_path), "--check-only"],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    assert "o200k_base.tiktoken" in result.stderr
    assert "No module named 'vllm'" not in result.stderr


@pytest.mark.parametrize("mode", ["judge", "model"])
def test_serving_launcher_routes_only_judge_through_offline_preflight(mode):
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else shutil.which("bash")
    if not bash or not Path(bash).is_file():
        pytest.skip("Bash unavailable")
    env = dict(os.environ, DRY_RUN="1")
    proc = subprocess.run([bash, "scripts/serve_eval_vllm.sh", mode], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    if mode == "judge":
        assert "scripts/serve_gptoss_offline.py" in proc.stdout
        assert "--vocab-dir" in proc.stdout
        assert "--reasoning-parser openai_gptoss" in proc.stdout
    else:
        assert "scripts/serve_gptoss_offline.py" not in proc.stdout
        assert "vllm.entrypoints.openai.api_server" in proc.stdout
