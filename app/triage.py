"""Offline, greedy ticket triage using the cached Qwen instruction model."""

import json
from dataclasses import dataclass
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 48
LABELS = ("delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account")


@dataclass(frozen=True)
class TriageResult:
    raw: str
    category: str | None


@lru_cache(maxsize=1)
def load_local_model():
    """Load once on first use. Propagate cache or model errors to the caller."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.float32)
    return tokenizer, model.to("cpu").eval()


def parse_category(raw: str) -> str | None:
    """Accept a single JSON member, including rejecting duplicate category keys."""
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return obj

    try:
        obj = json.loads(raw, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        return None
    if isinstance(obj, dict) and set(obj) == {"category"}:
        label = obj["category"]
        if isinstance(label, str) and label in LABELS:
            return label
    return None


def classify_ticket(text: str, prompt: str) -> TriageResult:
    """Return the newly generated response and validated category (None for invalid output)."""
    if prompt.count("{{ticket}}") != 1:
        raise ValueError("Expected one ticket placeholder.")
    tokenizer, model = load_local_model()
    content = prompt.replace("{{ticket}}", json.dumps(text, ensure_ascii=False))
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to("cpu")
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS)
    raw = tokenizer.decode(tokens[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                           clean_up_tokenization_spaces=False)
    return TriageResult(raw, parse_category(raw))
