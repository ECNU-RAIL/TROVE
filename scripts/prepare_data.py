"""
Prepare the Vision-OPD-6K files already present on the server.

Typical MATE-OPD usage:
    python scripts/prepare_data.py \
        --data-dir ../Vision-OPD-6K \
        --skip-download --image-field original_images

The generated parquet stores absolute paths. Run this command after moving the
 dataset to its final server location; a parquet generated on Windows contains
Windows paths and must not be reused on Linux.
"""

import argparse
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
import sys
from typing import Any

import datasets


REMOVE_HINT = (
    "Only focus on the objects inside the red bounding box in the image "
    "to answer this question."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Vision-OPD-6K training data.")
    parser.add_argument(
        "--data-dir",
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "Vision-OPD-6K")),
        help="Dataset directory containing train.jsonl and image folders",
    )
    parser.add_argument("--hf-repo", default="yuanqianhao/Vision-OPD-6K", help="HuggingFace dataset repo")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading and use files already in --data-dir")
    parser.add_argument(
        "--image-field",
        choices=("images", "original_images"),
        default="original_images",
        help="Dataset image field used as the primary student image",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Parquet output path; defaults to <data-dir>/train.parquet",
    )
    return parser.parse_args()


def download_dataset(repo_id: str, data_dir: str, image_field: str) -> None:
    from huggingface_hub import snapshot_download

    fields = (image_field, "teacher_images")
    snapshot_download(repo_id, repo_type="dataset", local_dir=data_dir,
                      allow_patterns=["train.jsonl", *(f"{field}/*" for field in fields)])
    for field in fields:
        directory = Path(data_dir) / field
        parts = sorted(directory.glob(f"{field}.tar.gz*"))
        if not parts:
            continue
        # Some releases split one tar stream across several files.
        with tempfile.TemporaryFile() as stream:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, stream)
            stream.seek(0)
            with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                archive.extractall(directory, filter="data")


def clean_question(problem: str) -> str:
    text = (problem or "").replace("<image>", "").strip()
    text = text.replace(f"\n\n{REMOVE_HINT}", "")
    text = text.replace(REMOVE_HINT, "")
    return text.strip()


def _resolve_dataset_path(data_dir: str, relative_path: str, field: str, index: int) -> str:
    if not relative_path:
        raise ValueError(f"record {index}: {field} contains an empty path")
    path = os.path.abspath(os.path.join(data_dir, relative_path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"record {index}: {field} file does not exist: {path}")
    return path


def _first_path(item: dict[str, Any], field: str, index: int, required: bool = True) -> str | None:
    values = item.get(field)
    if isinstance(values, str):
        values = [values]
    if not values:
        if required:
            raise ValueError(f"record {index}: missing required field '{field}'")
        return None
    return values[0]


def _build_prompt(problem: str, image_field: str) -> str:
    """Build a prompt with exactly one image placeholder for the primary image."""
    if image_field == "original_images":
        text = clean_question(problem)
    else:
        # Keep the existing prompt text, but normalize its image markers. The
        # parquet schema stores one primary image, so the loader must see one
        # corresponding ``<image>`` token even when the source JSONL omitted it.
        text = (problem or "").replace("<image>", "").strip()
    return f"<image>\n{text}" if text else "<image>"


def build_record(item: dict[str, Any], data_dir: str, image_field: str, index: int) -> dict[str, Any]:
    image_rel = _first_path(item, image_field, index)
    image_path = _resolve_dataset_path(data_dir, image_rel, image_field, index)

    teacher_rel = _first_path(item, "teacher_images", index, required=False)
    teacher_path = None
    if teacher_rel is not None:
        teacher_path = _resolve_dataset_path(data_dir, teacher_rel, "teacher_images", index)

    question = clean_question(item.get("problem", ""))
    prompt_problem = _build_prompt(item.get("problem", ""), image_field)
    record = {
        "data_source": "zwz_rl_vqa_bbox_teacher",
        "prompt": [{"role": "user", "content": prompt_problem}],
        "images": [{"path": image_path}],
        "ability": "visual_question_answering",
        "reward_model": {
            "style": "none",
            "ground_truth": item.get("answer", ""),
        },
        "extra_info": {
            "answer": item.get("answer", ""),
            "question": question,
            "source_extra_info": item.get("extra_info", {}),
            "image_field": image_field,
        },
    }
    if teacher_path is not None:
        record["bbox_images"] = [{"path": teacher_path}]
    return record


def convert_to_parquet(data_dir: str, image_field: str, output_file: str | None = None) -> None:
    jsonl_path = os.path.join(data_dir, "train.jsonl")
    if not os.path.exists(jsonl_path):
        print(f"Error: {jsonl_path} not found", file=sys.stderr)
        sys.exit(1)

    print(f"Converting train.jsonl using image field '{image_field}' ...")
    records = []
    errors = []
    with open(jsonl_path, encoding="utf-8") as file:
        for index, line in enumerate(file):
            if not line.strip():
                continue
            try:
                records.append(build_record(json.loads(line), data_dir, image_field, index))
            except (KeyError, TypeError, ValueError, FileNotFoundError) as error:
                errors.append(str(error))

    if errors:
        preview = "\n".join(f"  - {error}" for error in errors[:20])
        suffix = "" if len(errors) <= 20 else f"\n  ... and {len(errors) - 20} more"
        raise RuntimeError(f"Dataset validation failed for {len(errors)} records:\n{preview}{suffix}")
    if not records:
        raise RuntimeError(f"No records found in {jsonl_path}")

    dataset = datasets.Dataset.from_list(records)
    output_path = os.path.abspath(output_file or os.path.join(data_dir, "train.parquet"))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    dataset.to_parquet(output_path)
    print(f"Saved {len(records)} records to {output_path}")


def main() -> None:
    args = parse_args()
    data_dir = os.path.abspath(args.data_dir)
    os.makedirs(data_dir, exist_ok=True)

    if not args.skip_download:
        download_dataset(args.hf_repo, data_dir, args.image_field)

    convert_to_parquet(data_dir, args.image_field, args.output_file)
    print(f"\nData preparation complete. Training data is ready for this checkout.")


if __name__ == "__main__":
    main()
