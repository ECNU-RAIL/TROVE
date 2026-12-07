#!/usr/bin/env python3
"""Validate local Harmony vocab, then launch vLLM with the same Python/env.

No model downloads or package installation. --check-only loads only the small
Harmony tokenizer; a failure stops BEFORE vLLM allocates model/GPU resources.
"""
import argparse
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import runpy
import sys
import tempfile


VOCAB_NAME = "o200k_base.tiktoken"
VOCAB_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
VOCAB_URL = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
PROJECT = Path(__file__).resolve().parents[1]


def prepare_environment(vocab_dir, original_env):
    directory = Path(vocab_dir).expanduser().resolve()
    vocab = directory / VOCAB_NAME
    if not vocab.is_file():
        raise FileNotFoundError(f"Missing local Harmony vocab: {vocab}; upload the project's {VOCAB_NAME} here")
    payload = vocab.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != VOCAB_SHA256:
        raise ValueError(f"Corrupt {vocab}: SHA256={actual}; expected {VOCAB_SHA256}")
    # Rust Harmony uses SHA1(URL) as the filename in its own cache directory.
    # Populate this as well as the explicit local-file path for version compatibility.
    cache_dir = directory / ".harmony-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / hashlib.sha1(VOCAB_URL.encode()).hexdigest()
    if not cached.is_file() or hashlib.sha256(cached.read_bytes()).hexdigest() != VOCAB_SHA256:
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix="vocab-", delete=False) as f:
            temporary = Path(f.name)
            f.write(payload)
        try:
            os.replace(temporary, cached)
        finally:
            temporary.unlink(missing_ok=True)
    env = dict(original_env)
    # Explicitly overwrite inherited settings: the supplied directory was verified.
    env["TIKTOKEN_ENCODINGS_BASE"] = str(directory)
    env["TIKTOKEN_RS_CACHE_DIR"] = str(cache_dir)
    env["TIKTOKEN_CACHE_DIR"] = str(cache_dir)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-dir", default=str(PROJECT / "eval/harmony_vocab"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("server_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    server_args = args.server_args
    if server_args[:1] == ["--"]:
        server_args = server_args[1:]
    if not args.check_only and not server_args:
        parser.error("Pass --check-only, or -- followed by vLLM server options")
    try:
        env = prepare_environment(args.vocab_dir, os.environ)
        os.environ.update(env)
        print(f"Harmony Python: {sys.executable}", flush=True)
        print(f"Harmony vocab: {env['TIKTOKEN_ENCODINGS_BASE']}/{VOCAB_NAME}", flush=True)
        print(f"Harmony Rust cache: {env['TIKTOKEN_RS_CACHE_DIR']}", flush=True)
        import openai_harmony
        from openai_harmony import HarmonyEncodingName, load_harmony_encoding

        print(f"openai-harmony={version('openai-harmony')}; module={openai_harmony.__file__}", flush=True)
        encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        stop_tokens = encoding.stop_tokens_for_assistant_actions()
        if not stop_tokens:
            raise RuntimeError("Harmony returned no assistant stop tokens")
        print(f"PASS Harmony offline vocab and stop tokens: {stop_tokens}", flush=True)
    except Exception as exc:
        print(f"Harmony preflight failed BEFORE loading the model: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return 1
    if args.check_only:
        return 0
    # Keep the successful Harmony check and vLLM in the SAME Python process.
    # alter_sys gives vLLM its normal __main__/argv[0] for multiprocessing spawn.
    sys.argv = ["vllm.entrypoints.openai.api_server", *server_args]
    print("Starting vLLM with the validated Harmony environment", flush=True)
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
