"""ChatML rendering shared by the pair builder, the Kaggle notebook (a copy of the same few lines), the pipeline and the scorer.

Layout of one conversation:
  <|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n
  <|im_start|>user\n{উৎস: [১] ... [২] ...\n\nঅনুরোধ: request  |  or just the request}<|im_end|>\n
  <|im_start|>assistant\n{answer}<|im_end|>\n          <- training loss is on the answer and its <|im_end|> only
The prompt is built by hand, never with the tokenizer's own chat template (that one inserts "thinking" markers).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .config import REQUEST_LABEL, SYSTEM_PROMPT
from .normalize import to_bn_digits

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
Message = Dict[str, str]


def sources_block(texts: Sequence[str]) -> str:
    return "উৎস:\n" + "\n".join(f"[{to_bn_digits(str(i + 1))}] {t}" for i, t in enumerate(texts))


def user_message(request: str, source_texts: Optional[Sequence[str]] = None) -> str:
    """With sources: the numbered sources, then the request after 'অনুরোধ:' (the same label whether it asks to write, explain or answer)."""
    if source_texts:
        return sources_block(source_texts) + "\n\n" + REQUEST_LABEL + " " + request.strip()
    return request.strip()


def render_prompt(messages: Sequence[Message], system: str = SYSTEM_PROMPT) -> str:
    """Everything up to and including '<|im_start|>assistant\\n': what the model is given at answer time."""
    out = f"{IM_START}system\n{system}{IM_END}\n"
    for m in messages:
        out += f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n"
    return out + f"{IM_START}assistant\n"


def training_segments(messages: Sequence[Message], system: str = SYSTEM_PROMPT) -> List[Tuple[str, bool]]:
    """[(text, trained?)]: the assistant text plus its <|im_end|> is trained, everything else is context (masked)."""
    segs: List[Tuple[str, bool]] = [(f"{IM_START}system\n{system}{IM_END}\n", False)]
    for m in messages:
        if m["role"] == "assistant":
            segs.append((f"{IM_START}assistant\n", False))
            segs.append((m["content"] + IM_END, True))
            segs.append(("\n", False))
        else:
            segs.append((f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n", False))
    return segs
