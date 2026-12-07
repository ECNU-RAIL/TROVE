"""One shared answer-only protocol for MATE rollout, Teacher probes and GT CE."""

from copy import deepcopy

CHOICE_ONLY_INSTRUCTION = (
    "Answer format: output exactly ONE uppercase option letter: A, B, C, or D. "
    "Output the letter only, then stop. Do not output words such as 'Option' or 'I choose', "
    "the option text, explanations, punctuation, or any other text."
)


def normalize_choice_answer(answer):
    if not isinstance(answer, str) or answer.strip().upper() not in ("A", "B", "C", "D"):
        raise ValueError("Choice-only training requires a single answer letter A, B, C or D")
    return answer.strip().upper()


def add_choice_instruction(messages):
    """Append a label-independent instruction without mutating dataset records."""
    messages = deepcopy(messages)
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            if CHOICE_ONLY_INSTRUCTION not in content:
                message["content"] = content + "\n\n" + CHOICE_ONLY_INSTRUCTION
        elif isinstance(content, list):
            if not any(CHOICE_ONLY_INSTRUCTION in part.get("text", "") for part in content if isinstance(part, dict)):
                content.append({"type": "text", "text": CHOICE_ONLY_INSTRUCTION})
        else:
            raise ValueError("Choice-only prompt requires user text or multimodal content")
        return messages
    raise ValueError("Choice-only prompt requires a user question")
