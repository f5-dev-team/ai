"""조건 하나의 LLM 입력을 만들고, LLM 출력에서 확인된 근거만 남긴다.

조건 + 원문 조각 → LLM → {reason, quotes} → 대조 → ConditionResult

판정은 꺼져 있다. status는 항상 NEEDS_REVIEW이고, LLM은 이유 문장과 근거 구절만 쓴다.
학생 정보는 항목의 이름만 LLM에 보낸다. 값은 보내지 않는다.

LLM이 쓴 구절은 믿지 않는다. LLM에 보여 준 조각 안에 글자 그대로(공백만 정리) 있는 구절만 근거로
남긴다. 조각에 없는 구절을 근거로 내보내면 본문 근거는 Backend가 응답 전체를 버리고, 첨부 근거는
Backend가 글자를 대조하지 않으므로 틀린 구절이 학생 화면까지 간다.

순수 함수만 둔다. 로그를 남기지 않는다.
"""

import json
import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

from src.service.modules.condition_analysis.retrieval import Passage
from src.service.modules.condition_analysis.schemas import (
    ConditionInput,
    ConditionResult,
    ConditionStatus,
    Evidence,
)
from src.service.modules.condition_analysis.service import fallback_result
from src.service.modules.document_analysis.schemas import SourceLocation
from src.service.modules.document_analysis.sources import normalize_whitespace

PROMPT_VERSION = "v1"
PROMPT_PATH = Path(__file__).parent / "prompts" / "evidence.md"
SCHEMA_NAME = "condition_evidence"

# 조건 하나에 내보내는 근거의 최대 수
MAX_EVIDENCE = 3
# 이보다 짧은 구절은 근거로 쓰지 않는다(공백을 뺀 글자 수). "자", "이상" 같은 조각은 근거가 못 된다.
MIN_QUOTE_CHARS = 4
# 이유 문장의 최대 길이. 프롬프트는 150자 이내로 쓰게 한다.
MAX_REASON_CHARS = 300

_HANGUL = re.compile(r"[가-힣]")


class AnswerError(Exception):
    """LLM 출력을 쓸 수 없다. 오류의 종류만 담는다(출력 원문에는 공고 글이 섞여 있다)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@cache
def load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def answer_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "quotes": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["reason", "quotes"],
        "additionalProperties": False,
    }


def build_user_message(
    condition: ConditionInput, profile_keys: Sequence[str], passages: Sequence[Passage]
) -> str:
    """LLM에 보내는 사용자 메시지. 학생 정보는 항목의 이름만 들어간다."""
    lines = [
        "## 조건",
        f"- 항목: {condition.field}",
        f"- 설명: {normalize_whitespace(condition.description or '') or '없음'}",
        f"- 공고에서 뽑은 구절: {normalize_whitespace(condition.source_quote or '') or '없음'}",
        "",
        "## 학생이 입력한 정보 항목",
        ", ".join(profile_keys) if profile_keys else "없음",
        "",
        "## 원문 조각",
    ]
    for number, passage in enumerate(passages, start=1):
        lines += [f"[조각 {number} · {_place(passage)}]", passage.text, ""]
    return "\n".join(lines).rstrip() + "\n"


def _place(passage: Passage) -> str:
    if passage.document_id is None:
        return "본문"
    if passage.page is None:
        return "첨부 문서"
    return f"첨부 문서 · {passage.page}쪽"


def read_answer(text: str, condition_id: str, passages: Sequence[Passage]) -> ConditionResult:
    """LLM 출력 → 결과. 조각에 없는 구절은 버린다. 출력을 쓸 수 없으면 AnswerError.

    확인된 근거가 하나도 없으면 "근거 없음" 결과를 돌려준다(LLM이 쓴 이유는 쓰지 않는다).
    """
    reason, quotes = _parse(text)
    evidence = verified_evidence(quotes, passages)
    if not evidence:
        return fallback_result(condition_id)
    return ConditionResult(
        condition_id=condition_id,
        # 판정은 꺼져 있다. 근거와 이유만 전한다.
        status=ConditionStatus.NEEDS_REVIEW,
        reason=_checked_reason(reason),
        evidence=evidence,
    )


def _parse(text: str) -> tuple[str, list[object]]:
    try:
        data = json.loads(text)
    except ValueError:
        raise AnswerError("not_json") from None
    if not isinstance(data, dict):
        raise AnswerError("not_object")
    reason, quotes = data.get("reason"), data.get("quotes")
    if not isinstance(reason, str) or not isinstance(quotes, list):
        raise AnswerError("wrong_shape")
    return reason, quotes


def verified_evidence(quotes: Sequence[object], passages: Sequence[Passage]) -> list[Evidence]:
    """조각 안에 글자 그대로 있는 구절만 근거로 만든다. 위치는 그 구절이 든 조각의 것이다."""
    texts = [passage.normalized for passage in passages]
    evidence: list[Evidence] = []
    seen: set[str] = set()
    for raw in quotes:
        if len(evidence) >= MAX_EVIDENCE:
            break
        if not isinstance(raw, str):
            continue
        quote = normalize_whitespace(raw)
        if len(quote.replace(" ", "")) < MIN_QUOTE_CHARS or quote in seen:
            continue
        passage = next(
            (passage for passage, text in zip(passages, texts, strict=True) if quote in text), None
        )
        if passage is None:
            continue
        seen.add(quote)
        evidence.append(
            Evidence(
                quote=quote,
                # section은 쓰지 않는다(null).
                source_location=SourceLocation(document_id=passage.document_id, page=passage.page),
            )
        )
    return evidence


def _checked_reason(reason: str) -> str:
    cleaned = normalize_whitespace(reason)
    if not cleaned:
        raise AnswerError("blank_reason")
    if not _HANGUL.search(cleaned):
        raise AnswerError("reason_not_korean")
    if len(cleaned) > MAX_REASON_CHARS:
        raise AnswerError("reason_too_long")
    return cleaned
