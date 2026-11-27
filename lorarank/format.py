from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_MESSAGE_COLUMNS = ("messages", "conversations", "conversation")
_TEXT_COLUMNS = ("text", "content", "document")
_PAIRS = (
    ("prompt", "completion"),
    ("prompt", "response"),
    ("instruction", "output"),
    ("instruction", "response"),
    ("question", "answer"),
    ("input", "output"),
    ("query", "response"),
    ("source", "target"),
)
_ROLE_MAP = {
    "human": "user",
    "gpt": "assistant",
    "bot": "assistant",
    "user": "user",
    "assistant": "assistant",
    "system": "system",
}


@dataclass(frozen=True)
class FormatSpec:
    """How a dataset row becomes a string."""

    mode: str
    completion_only: bool
    text_column: str | None = None
    messages_column: str | None = None
    prompt_column: str | None = None
    response_column: str | None = None

    @property
    def description(self) -> str:
        if self.mode == "messages":
            scored = "completion tokens" if self.completion_only else "full conversation"
            return f"messages column {self.messages_column!r}, scoring {scored}"
        if self.mode == "pair":
            scored = "response tokens" if self.completion_only else "prompt and response"
            return (
                f"columns {self.prompt_column!r} + {self.response_column!r}, "
                f"scoring {scored}"
            )
        return f"text column {self.text_column!r}, scoring every token"


def resolve_format(
    columns: Sequence[str],
    *,
    text_column: str | None = None,
    messages_column: str | None = None,
    prompt_column: str | None = None,
    response_column: str | None = None,
    completion_only: bool = False,
) -> tuple[FormatSpec, list[str]]:
    """Pick dataset columns. Explicit columns win; otherwise detect them."""

    present = set(columns)
    explicit = [text_column, messages_column, prompt_column, response_column]
    if any(column is not None for column in explicit):
        return _explicit_format(
            present,
            text_column=text_column,
            messages_column=messages_column,
            prompt_column=prompt_column,
            response_column=response_column,
            completion_only=completion_only,
        )
    return _detect_format(present, completion_only=completion_only)


def render_ids(example: Mapping, tokenizer, spec: FormatSpec) -> tuple[list[int], int]:
    """Token ids for one row, and how many leading tokens are prompt context.

    The prompt length is 0 when the whole sequence is scored. The first token
    is still unscored, because it has no conditional probability.
    """

    if spec.mode == "messages":
        assert spec.messages_column is not None
        messages = normalize_messages(example[spec.messages_column])
        if spec.completion_only and len(messages) >= 2:
            prompt_ids = chat_token_ids(tokenizer, messages[:-1], add_generation_prompt=True)
            full_ids = chat_token_ids(tokenizer, messages, add_generation_prompt=False)
            return align_prompt(full_ids, prompt_ids)
        return chat_token_ids(tokenizer, messages, add_generation_prompt=False), 0

    if spec.mode == "text":
        assert spec.text_column is not None
        return encode_text(tokenizer, _as_text(example[spec.text_column]), add_special_tokens=True), 0

    assert spec.prompt_column is not None and spec.response_column is not None
    prompt = _as_text(example[spec.prompt_column])
    response = _as_text(example[spec.response_column])
    if spec.completion_only:
        return _pair_completion_ids(tokenizer, prompt, response)
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return encode_text(tokenizer, text, add_special_tokens=False), 0
    return encode_text(tokenizer, f"{prompt}\n{response}", add_special_tokens=True), 0


def normalize_messages(raw) -> list[dict[str, str]]:
    if isinstance(raw, str):
        raw = json.loads(raw)
    if isinstance(raw, Mapping):
        raw = [raw]
    messages: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError(f"message is not an object: {item!r}")
        if "role" in item and "content" in item:
            role = str(item["role"])
            content = _content_to_text(item["content"])
        elif "from" in item and "value" in item:
            role = _ROLE_MAP.get(str(item["from"]), str(item["from"]))
            content = _content_to_text(item["value"])
        else:
            raise ValueError("messages need role/content or from/value fields")
        messages.append({"role": role, "content": content})
    return messages


def chat_token_ids(tokenizer, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
    try:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=False,
        )
    except TypeError:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(token) for token in encoded]


def encode_text(tokenizer, text: str, add_special_tokens: bool) -> list[int]:
    encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    return [int(token) for token in encoded]


def align_prompt(full_ids: list[int], prompt_ids: list[int]) -> tuple[list[int], int]:
    """Use the prompt ids as a mask when they are a prefix of the full text.

    Chat templates usually satisfy that. When they do not, mask the same
    number of leading tokens on the full encoding so the scored tail is the
    response length the template produced.
    """

    if prompt_ids and full_ids[: len(prompt_ids)] == list(prompt_ids):
        return full_ids, len(prompt_ids)
    prompt_len = min(len(prompt_ids), max(len(full_ids) - 1, 0))
    return full_ids, prompt_len


def _explicit_format(
    present: set[str],
    *,
    text_column: str | None,
    messages_column: str | None,
    prompt_column: str | None,
    response_column: str | None,
    completion_only: bool,
) -> tuple[FormatSpec, list[str]]:
    for column in (text_column, messages_column, prompt_column, response_column):
        if column is not None and column not in present:
            raise ValueError(f"column {column!r} is not in the dataset (columns: {_listed(present)})")
    if prompt_column is not None or response_column is not None:
        if not prompt_column or not response_column:
            raise ValueError("pass both a prompt column and a response column")
        return (
            FormatSpec(
                mode="pair",
                completion_only=completion_only,
                prompt_column=prompt_column,
                response_column=response_column,
            ),
            [],
        )
    if messages_column is not None:
        return (
            FormatSpec(
                mode="messages",
                completion_only=completion_only,
                messages_column=messages_column,
            ),
            [],
        )
    warnings: list[str] = []
    score_completion = completion_only
    if completion_only:
        warnings.append(
            "completion-only scoring needs a prompt and a response; "
            f"scoring every token of {text_column!r} instead"
        )
        score_completion = False
    return (
        FormatSpec(mode="text", completion_only=score_completion, text_column=text_column),
        warnings,
    )


def _detect_format(present: set[str], completion_only: bool) -> tuple[FormatSpec, list[str]]:
    messages_column = _first(present, _MESSAGE_COLUMNS)
    pair = _first_pair(present)
    text_column = _first(present, _TEXT_COLUMNS)
    warnings: list[str] = []

    if completion_only and messages_column is not None:
        return (
            FormatSpec(
                mode="messages",
                completion_only=True,
                messages_column=messages_column,
            ),
            warnings,
        )
    if completion_only and pair is not None:
        prompt_column, response_column = pair
        return (
            FormatSpec(
                mode="pair",
                completion_only=True,
                prompt_column=prompt_column,
                response_column=response_column,
            ),
            warnings,
        )
    if messages_column is not None:
        return (
            FormatSpec(
                mode="messages",
                completion_only=False,
                messages_column=messages_column,
            ),
            warnings,
        )
    if text_column is not None:
        if completion_only:
            warnings.append(
                "completion-only scoring needs a prompt and a response; "
                f"scoring every token of {text_column!r} instead"
            )
        return (
            FormatSpec(mode="text", completion_only=False, text_column=text_column),
            warnings,
        )
    if pair is not None:
        prompt_column, response_column = pair
        return (
            FormatSpec(
                mode="pair",
                completion_only=False,
                prompt_column=prompt_column,
                response_column=response_column,
            ),
            warnings,
        )
    raise ValueError(f"could not find text, messages, or a prompt/response pair in {_listed(present)}")


def _pair_completion_ids(tokenizer, prompt: str, response: str) -> tuple[list[int], int]:
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        prompt_ids = chat_token_ids(tokenizer, messages[:1], add_generation_prompt=True)
        full_ids = chat_token_ids(tokenizer, messages, add_generation_prompt=False)
        return align_prompt(full_ids, prompt_ids)
    prompt_ids = encode_text(tokenizer, prompt, add_special_tokens=True)
    response_ids = encode_text(tokenizer, response, add_special_tokens=False)
    return prompt_ids + response_ids, len(prompt_ids)


def _first(present: set[str], candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        if name in present:
            return name
    return None


def _first_pair(present: set[str]) -> tuple[str, str] | None:
    for prompt_column, response_column in _PAIRS:
        if prompt_column in present and response_column in present:
            return prompt_column, response_column
    return None


def _listed(present: set[str]) -> str:
    if not present:
        return "(none)"
    return ", ".join(sorted(present))


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return _content_to_text(value)


def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and "text" in part:
                parts.append(str(part["text"]))
        return "".join(parts)
    return str(content)
