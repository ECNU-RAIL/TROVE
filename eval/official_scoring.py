"""Vision-OPD 06860e6 scoring rules, with explicit optional dependency tracking.

Preserves upstream extraction and rule decisions, including POPE/MMVP fallthrough.
API errors/empty or malformed verdicts still fail closed instead of becoming wrong
answers. This adapter does not claim to reproduce unspecified paper service settings.
"""

import hashlib
import importlib.util
from importlib import metadata
import inspect
from pathlib import Path


OFFICIAL_COMMIT = "06860e69b5ed9dc24e96ca5c855f3a4ef25976aa"
OFFICIAL_JUDGE_SHA256 = "abbe11dacf7fae19728ca16407a02c91d04a9bc8ea72edd3b4a91b6224f4b670"


class OfficialProtocol:
    def __init__(self, mathruler_mode="auto"):
        path = Path(__file__).with_name("judge_qwenlm.py")
        source = path.read_text(encoding="utf-8")
        if hashlib.sha256(source.encode()).hexdigest() != OFFICIAL_JUDGE_SHA256:
            raise ValueError("judge_qwenlm.py differs from the audited Vision-OPD revision; upload the packaged copy")
        spec = importlib.util.spec_from_file_location("visionopd_original_judge", path)
        self.upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.upstream)
        self.grade_answer = None
        dependency = {"enabled": False, "requested": mathruler_mode}
        if mathruler_mode != "disabled":
            try:
                from mathruler.grader import grade_answer
            except ImportError:
                if mathruler_mode == "required":
                    raise RuntimeError("mathruler is required but unavailable in this Python environment")
                print("Official scoring: mathruler unavailable; using the upstream no-mathruler fallback.", flush=True)
            else:
                self.grade_answer = grade_answer
                try:
                    version = metadata.version("mathruler")
                except metadata.PackageNotFoundError:
                    version = "unpackaged"
                module_path = Path(inspect.getfile(grade_answer))
                dependency.update(enabled=True, version=version,
                                  source_sha256=hashlib.sha256(module_path.read_bytes()).hexdigest())
        self.metadata = {"official_commit": OFFICIAL_COMMIT,
                         "judge_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                         "mathruler": dependency,
                         "invalid_judge_policy": "stop_without_score"}
        import json
        signature = hashlib.sha256(json.dumps(self.metadata, sort_keys=True).encode()).hexdigest()[:16]
        self.version = f"visionopd-06860e6-rules-v1-{signature}"
        print(f"Official scoring: {self.version}; mathruler={dependency}", flush=True)

    def extract_answer(self, raw):
        return self.upstream.extract_answer(raw)

    def rule_match(self, bench, gt, answer):
        # Mirror the actual upstream main loop, not an idealized interpretation
        # of its helper functions. Input verdict fields are deliberately ignored.
        correct = False
        has_special_verdict = False
        if bench in self.upstream.POPE_BENCHMARKS:
            if self.upstream.pope_extract(answer) == gt.strip().lower():
                correct = has_special_verdict = True
        if not correct and bench in self.upstream.MMVP_BENCHMARKS:
            predicted = self.upstream.mmvp_extract(answer)
            if predicted and predicted == gt.strip().lower():
                correct = has_special_verdict = True
        if not correct and self.grade_answer is not None:
            try:
                correct = bool(self.grade_answer(gt, answer))
            except Exception:
                correct = False
        letter_correct = False
        if not correct and bench in self.upstream.MCQ_BENCHMARKS:
            try:
                letter_correct = self.upstream.first_letter_match(gt, answer)
            except Exception:
                pass
        if correct and not has_special_verdict:
            return "mathruler"
        if letter_correct:
            return "first letter"
        return None

    @staticmethod
    def parse_judge(text):
        value = text.strip().lower()
        if value not in ("yes", "no"):
            raise ValueError(f"Judge did not return an unambiguous Yes/No: {text[:160]!r}")
        return value.title()
