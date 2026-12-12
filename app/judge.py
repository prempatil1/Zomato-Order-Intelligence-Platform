"""Strict local evaluation of one frozen answer, with one format-only retry."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from app.triage import load_local_model

DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")
RUBRIC = Path("prompts/judge_rubric.txt")
BUDGET = 128
FORMAT = ('Evaluate only the named dimension. Return exactly one compact JSON object with keys '
          '"score" (integer 1 to 5) and "reason" (short specific nonempty text). No Markdown or prose.')
RETRY = "Return only the required score-and-reason JSON object. Correct the format; preserve your substantive judgment."
FENCE = re.compile(r"\x60{3}json[ \t]*\r?\n(.*?)\r?\n\x60{3}", re.DOTALL)


def instructions():
    blocks = RUBRIC.read_text(encoding="utf-8").strip().split("\n\n")
    if len(blocks) != 7 or not blocks[-1].startswith("Output exactly one JSON object."):
        raise ValueError("Unexpected rubric section structure")
    result = {}
    for dimension, section in zip(DIMENSIONS, blocks[1:-1], strict=True):
        if not section.startswith(dimension.capitalize() + " — ") or re.findall(r"\b([1-5]) — ", section) != list("54321"):
            raise ValueError(f"Unexpected rubric scale for {dimension}")
        result[dimension] = "\n\n".join((blocks[0], section, FORMAT))
    return result


def unwrap(raw):
    match = FENCE.fullmatch(raw.strip())
    return (match.group(1), True) if match else (raw, False)


def parse_dimension(raw):
    body, wrapped = unwrap(raw)
    grade = json.loads(body, object_pairs_hook=unique_keys)
    validate_grade(grade)
    return grade, wrapped


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def validate_grade(grade):
    if not isinstance(grade, dict) or set(grade) != {"score", "reason"}:
        raise ValueError("Expected score and reason")
    if type(grade["score"]) is not int or not 1 <= grade["score"] <= 5:
        raise ValueError("Expected an integer score from 1 to 5")
    if not isinstance(grade["reason"], str) or not grade["reason"].strip():
        raise ValueError("Expected a nonempty reason")


def parse(raw):
    grades = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(grades, dict) or set(grades) != set(DIMENSIONS):
        raise ValueError("Expected exactly five dimensions")
    for grade in grades.values():
        validate_grade(grade)
    return grades


def generate(chat):
    tokenizer, model = load_local_model()
    inputs = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to("cpu")
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=BUDGET)
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)


def inspect_attempt(number, raw):
    try:
        grade, wrapped = parse_dimension(raw)
    except (ValueError, RecursionError) as exc:
        return dict(number=number, raw=raw, valid=False, wrapped=unwrap(raw)[1], error=str(exc)), None
    return dict(number=number, raw=raw, valid=True, wrapped=wrapped, error=None), grade


def judge_dimension(dimension, chat, generate_fn):
    attempts = []
    for number in (1, 2):
        raw = generate_fn(chat)
        attempt, grade = inspect_attempt(number, raw)
        attempts.append(attempt)
        if grade is not None:
            return dict(dimension=dimension, grade=grade, attempts=attempts, accepted_attempt=number)
        chat = [{"role": "system", "content": chat[0]["content"] + "\n\n" + RETRY}, chat[1]]
    return dict(dimension=dimension, grade=None, attempts=attempts, accepted_attempt=None)


@dataclass
class JudgeResult:
    valid: bool
    grades: dict | None
    dimensions: dict
    failed_dimension: str | None


def judge_answer(question, reference_policy, retrieved_context, assistant_answer, *, generate_fn=generate,
                 resolve=None):
    evidence = dict(customer_question=question, expected_reference_policy=reference_policy,
                    actual_retrieved_context=retrieved_context, original_assistant_answer=assistant_answer)
    payload = json.dumps(evidence, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")
    dimensions = {}
    for name, instruction in instructions().items():
        chat = [{"role": "system", "content": instruction}, {"role": "user", "content": payload}]
        def run():
            return judge_dimension(name, chat, generate_fn)
        entry = resolve(name, chat, run) if resolve else run()
        dimensions[name] = entry
        if entry["accepted_attempt"] is None:
            return JudgeResult(False, None, dimensions, name)
    grades = parse(json.dumps({k: v["grade"] for k, v in dimensions.items()}))
    return JudgeResult(True, grades, dimensions, None)
