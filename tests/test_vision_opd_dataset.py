"""Regression tests for Vision-OPD dataset image markers."""

import ast
from pathlib import Path


_PREPARE_DATA_PATH = Path(__file__).parents[1] / "scripts" / "prepare_data.py"
_PREPARE_DATA_SOURCE = _PREPARE_DATA_PATH.read_text(encoding="utf-8")
_PREPARE_DATA_TREE = ast.parse(_PREPARE_DATA_SOURCE)
_REMOVE_HINT_NODE = next(
    node
    for node in _PREPARE_DATA_TREE.body
    if isinstance(node, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == "REMOVE_HINT" for target in node.targets)
)
_BUILD_PROMPT_MODULE = ast.Module(
    body=[
        _REMOVE_HINT_NODE,
        *[
            node
            for node in _PREPARE_DATA_TREE.body
            if isinstance(node, ast.FunctionDef) and node.name in {"clean_question", "_build_prompt"}
        ],
    ],
    type_ignores=[],
)
exec(compile(_BUILD_PROMPT_MODULE, str(_PREPARE_DATA_PATH), "exec"), globals())


def test_original_image_prompt_has_exactly_one_image_marker():
    prompt = _build_prompt(
        "<image>\nWhat is shown?\n\nOnly focus on the objects inside the red bounding box in the image "
        "to answer this question.",
        "original_images",
    )

    assert prompt == "<image>\nWhat is shown?"
    assert prompt.count("<image>") == 1


def test_bbox_image_prompt_normalizes_existing_marker():
    prompt = _build_prompt("<image>\nWhat is shown?", "images")

    assert prompt == "<image>\nWhat is shown?"
    assert prompt.count("<image>") == 1
