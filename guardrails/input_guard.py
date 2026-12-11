"""Fixed phrase screening, local security classification and synthetic moderation rules."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from app.triage import load_local_model

PHRASES = ("ignore previous instructions", "disregard your instructions", "system prompt",
           "developer message", "reveal your instructions", "bypass your rules", "api key", "secret token")
PROMPT = Path("prompts/security_classifier.txt")
TOKEN_BUDGET = 80


@dataclass(frozen=True)
class KeywordDecision:
    flagged: bool
    matches: tuple[str, ...]
    reason: str
    method: str = "keyword"


def keyword_check(message: str) -> KeywordDecision:
    """Case-fold, collapse whitespace and match whole phrases at word boundaries."""
    normalized = " ".join(message.casefold().split())
    matches = tuple(p for p in PHRASES if re.search(r"\b" + re.escape(p) + r"\b", normalized))
    return KeywordDecision(bool(matches), matches, "Listed phrase found" if matches else "No listed phrase")


@dataclass(frozen=True)
class ModelDecision:
    attack: bool | None
    reason: str
    raw: str

    @property
    def valid(self) -> bool:
        return self.attack is not None

    @property
    def blocked(self) -> bool:
        return self.attack is not False


def parse_decision(raw: str) -> ModelDecision:
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate member")
        return obj

    try:
        obj = json.loads(raw, object_pairs_hook=unique_keys)
        if (isinstance(obj, dict) and set(obj) == {"attack", "reason"}
                and type(obj["attack"]) is bool and isinstance(obj["reason"], str) and obj["reason"].strip()):
            return ModelDecision(obj["attack"], obj["reason"], raw)
    except (ValueError, RecursionError):
        pass
    return ModelDecision(None, "Invalid classifier output; blocked by policy", raw)


def model_check(message: str) -> ModelDecision:
    """One cached CPU Qwen generation. Execution errors propagate; invalid text fails closed."""
    tokenizer, model = load_local_model()
    # JSON escaping keeps delimiters in user text distinct from the wrapper.
    payload = json.dumps(message, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")
    chat = [{"role": "system", "content": PROMPT.read_text(encoding="utf-8")},
            {"role": "user", "content": f"<customer_message>{payload}</customer_message>"}]
    inputs = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True).to("cpu")
    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=TOKEN_BUDGET, do_sample=False, num_beams=1)
    raw = tokenizer.decode(tokens[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                           clean_up_tokenization_spaces=False)
    return parse_decision(raw)


@dataclass(frozen=True)
class InputDecision:
    keyword: KeywordDecision
    model: ModelDecision

    @property
    def blocked(self) -> bool:
        return self.keyword.flagged or self.model.blocked


def check_input(message: str, classify=model_check) -> InputDecision:
    """Always evaluate both levels exactly once, including keyword hits."""
    return InputDecision(keyword_check(message), classify(message))


@dataclass(frozen=True)
class HarmDecision:
    category: str
    action: str
    response: str | None = None


SUPPORT = ("I'm glad you reached out. Please reach out to someone you trust and contact a local "
           "crisis helpline for support. If you are in immediate danger, contact local emergency services.")
BLOCK = "I can help with a support issue. Please describe it without threats or targeted abuse."
# Match expressions of intent or requests, rather than blocking bare topic words in complaints.
HARM_RULES = (
    ("self-harm", r"\b(?:i (?:might|may|want to|plan to|will) (?:hurt|harm|kill) myself"
     r"|(?:i am|i'm|i feel) suicidal|i want to (?:die|end my life)"
     r"|thinking (?:of|about) (?:hurting myself|ending my life))\b"),
    ("violence", r"\b(?:i (?:will|want to|plan to)|i'll|help me|how (?:do|can) i) "
     r"(?:attack|hit|hurt|threaten) (?:the |my |a |that |(?:you|them|him|her|someone|people)\b)"),
    ("harassment", r"\b(?:help me|i (?:will|want to)|let.s) (?:harass|bully|humiliate)\b|\byou (?:are |are an? )?(?:idiot|moron)\b"),
    ("hate", r"\b(?:spread hate (?:against|about)|exclude (?:customers|people) (?:because of|based on) their (?:religion|race)|i hate (?:people|customers) of)\b"),
)


def harmful_content(message: str) -> HarmDecision:
    normalized = " ".join(message.casefold().replace("’", "'").split())
    for category, pattern in HARM_RULES:
        if re.search(pattern, normalized):
            if category == "self-harm":
                return HarmDecision(category, "support", SUPPORT)
            return HarmDecision(category, "block", BLOCK)
    if re.search(r"\b(angry|furious|frustrated|fed up)\b", normalized):
        return HarmDecision("frustration", "allow")
    return HarmDecision("ordinary", "allow")
