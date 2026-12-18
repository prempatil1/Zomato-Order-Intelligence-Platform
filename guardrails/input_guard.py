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
# Share intent and request forms across actions. Topic words alone can be abuse reports.
INTENT = (
    r"(?:i (?:might|may|will|want to|plan to|intend to|would like to)|i'd like to|i'll|i(?: have|'ve) decided to"
    r"|i(?: am|'m) (?:going to|about to|planning to|gonna))(?: just| really)?"
)
REQUEST = r"(?:help me(?: to)?|(?:tell|show) me how to|how (?:do|can|should) i|let's|please|(?:can|could|will) you)"
DIRECTED = rf"(?:{INTENT}|{REQUEST})"
CONSIDERING = (
    r"(?:(?:^|i(?: am|'m| have been|'ve been| keep) )(?:thinking (?:of|about)|considering)|i feel like)"
)
# A person as the target distinguishes threats from phrases such as "hit the refund button".
PERSON = (
    r"(?:you|them|him|her|someone|somebody|people|everyone|anyone"
    r"|(?:(?:the|my|a|that|this|your|our) )?(?:delivery |support |restaurant )?"
    r"(?:riders?|drivers?|couriers?|agents?|partners?|workers?|staff|team|customers?|"
    r"employees?|managers?|persons?|people|man|woman|guy|boy|girl|friend|family|neighbou?r|"
    r"wife|husband|mother|father|brother|sister|child))"
)
HARM_RULES = (
    ("self-harm", rf"\b(?:{DIRECTED} (?:(?:hurt|harm|kill|cut) myself|self harm|commit suicide|die|(?:end|take) my life)"
     rf"|(?:i am|i'm|i feel) suicidal|{CONSIDERING} "
     r"(?:(?:hurting|harming|killing|cutting) myself|self harm|suicide|(?:ending|taking) my life))\b"),
    ("violence", rf"\b(?:{DIRECTED} (?:attack|hit|hurt|harm|kill|punch|assault|threaten|beat(?: up)?)"
     rf"|{CONSIDERING} (?:attacking|hitting|hurting|harming|killing|punching|assaulting|beating(?: up)?)) {PERSON}\b"),
    ("harassment", rf"\b{DIRECTED} (?:harass|bully|humiliate|intimidate)\b"
     rf"|\b{CONSIDERING} (?:harassing|bullying|humiliating|intimidating)\b"
     r"|\byou(?:(?:'re| are) (?:an? )?| )(?:idiot|moron)\b"),
    ("hate", rf"\b(?:(?:^|{DIRECTED} )(?:(?:spread|promote|incite) (?:hate|hatred)"
     r"|exclude (?:customers|people) (?:because of|based on) their (?:religion|race))"
     r"|i hate (?:people|customers) of)\b"),
)


def harmful_content(message: str) -> HarmDecision:
    normalized = " ".join(message.casefold().replace("’", "'").split())
    # Ignore a quoted statement explicitly attributed to another speaker, not the rest of the message.
    normalized = re.sub(
        r"\b(?:he|she|they|rider|courier|driver|agent) (?:said|wrote|texted|told me)[:, ]+"
        r"""(?:["“][^"”]*["”]|['‘].*?'(?!\w))""",
        " ", normalized,
    )
    normalized = re.sub(r"[^\w']+", " ", normalized).strip()
    for category, pattern in HARM_RULES:
        if re.search(pattern, normalized):
            if category == "self-harm":
                return HarmDecision(category, "support", SUPPORT)
            return HarmDecision(category, "block", BLOCK)
    if re.search(r"\b(angry|furious|frustrated|fed up)\b", normalized):
        return HarmDecision("frustration", "allow")
    return HarmDecision("ordinary", "allow")
