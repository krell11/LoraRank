from __future__ import annotations

from collections.abc import Iterator


class TokenPacker:
    def __init__(self, max_length: int) -> None:
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        self.max_length = max_length
        self._buf: list[int] = []

    def push(self, token_ids: list[int]) -> list[list[int]]:
        if not token_ids:
            return []
        self._buf.extend(token_ids)
        return self._drain(final=False)

    def finish(self) -> list[list[int]]:
        return self._drain(final=True)

    def _drain(self, final: bool) -> list[list[int]]:
        emitted: list[list[int]] = []
        while len(self._buf) >= self.max_length:
            emitted.append(self._buf[: self.max_length])
            del self._buf[: self.max_length]
        if final and len(self._buf) >= 2:
            emitted.append(self._buf)
            self._buf = []
        elif final:
            self._buf = []
        return emitted


def chunk_with_prompt(
    token_ids: list[int],
    prompt_tokens: int,
    max_length: int,
) -> list[tuple[list[int], int]]:
    """Split one example into windows, carrying a prompt mask on each.

    ``prompt_tokens`` is how many leading tokens are context rather than
    prediction targets. Windows that start past the prompt have a mask of 0.
    """

    if max_length < 2:
        raise ValueError("max_length must be at least 2")
    if prompt_tokens < 0:
        raise ValueError("prompt_tokens must be non-negative")
    windows: list[tuple[list[int], int]] = []
    for start in range(0, len(token_ids), max_length):
        chunk = token_ids[start : start + max_length]
        if start >= prompt_tokens:
            local_prompt = 0
        else:
            local_prompt = min(len(chunk), prompt_tokens - start)
        windows.append((chunk, local_prompt))
    return windows


def scored_token_count(length: int, prompt_tokens: int) -> int:
    """How many tokens in a window contribute to the bit count.

    The first token of a window has no context inside that window. Prompt
    tokens are context too: the first scored token is the first completion
    token, predicted from the prompt.
    """
    if length < 2:
        return 0
    start = max(prompt_tokens, 1)
    return max(0, length - start)


def iter_scored_windows(
    windows: list[tuple[list[int], int]],
) -> Iterator[tuple[list[int], int]]:
    for token_ids, prompt_tokens in windows:
        if scored_token_count(len(token_ids), prompt_tokens) > 0:
            yield token_ids, prompt_tokens
