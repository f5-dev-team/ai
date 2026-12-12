"""조건 하나의 LLM 입력을 만들고, LLM 출력에서 확인된 것만 남긴다.

조건 + 학생 정보 + 원문 조각 → LLM → {status, reason, quotes} → 대조와 안전장치 → ConditionResult

LLM은 의견(MET·NOT_MET·NEEDS_REVIEW), 이유 문장, 근거 구절을 쓴다. Backend는 AI가 MET이나
NOT_MET을 줘도 그 조건의 최종 판정을 확인 필요로 유지하고, 화면에 의견과 근거만 보여 준다.

LLM의 출력은 그대로 믿지 않는다.

- 구절: LLM에 보여 준 조각 안에 글자 그대로(공백만 정리) 있는 것만 근거로 남긴다. 조각에 없는
  구절을 내보내면 본문 근거는 Backend가 응답 전체를 버리고, 첨부 근거는 Backend가 글자를 대조하지
  않으므로 틀린 구절이 학생 화면까지 간다.
- 의견: 확인된 근거가 없으면 NEEDS_REVIEW다. 판단할 학생 값이 없거나 학과·거주지처럼 코드만 오는
  조건이면 LLM이 MET·NOT_MET을 냈어도 NEEDS_REVIEW로 내린다(profile.py).

순수 함수만 둔다. 로그를 남기지 않는다.
"""

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from src.service.modules.condition_analysis.profile import (
    CODE_ONLY_FIELDS,
    canonical_profile,
    may_judge,
)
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

PROMPT_VERSION = "v5"
PROMPT_PATH = Path(__file__).parent / "prompts" / "evidence.md"
SCHEMA_NAME = "condition_opinion"

# 조건 하나에 내보내는 근거의 최대 수
MAX_EVIDENCE = 3
# 이보다 짧은 구절은 근거로 쓰지 않는다(공백을 뺀 글자 수). "자", "이상" 같은 조각은 근거가 못 된다.
MIN_QUOTE_CHARS = 4
# 이유 문장의 최대 길이. 프롬프트는 두 문장, 150자 이내로 쓰게 한다.
MAX_REASON_CHARS = 300

# LLM이 의견을 냈지만 코드가 확인 필요로 내렸을 때의 이유. 화면에 그대로 보이는 문장이다.
NO_STUDENT_VALUE_REASON = (
    "입력된 학생 정보만으로는 판단하기 어려워요. 공고의 해당 내용을 직접 확인해 주세요."
)
CODE_ONLY_REASON = (
    "학과와 거주지는 코드로만 저장돼 있어 공고 내용과 비교할 수 없어요. "
    "공고의 해당 내용을 직접 확인해 주세요."
)

_HANGUL = re.compile(r"[가-힣]")
_STATUSES = {status.value: status for status in ConditionStatus}


class AnswerError(Exception):
    """LLM 출력을 쓸 수 없다. 오류의 종류만 담는다(출력에는 공고 글과 학생 정보가 섞여 있다)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Answer:
    """LLM 출력을 확인한 결과."""

    result: ConditionResult
    # 버린 구절의 수(이유별). not_in_passages, too_short, duplicate, not_text, over_limit
    dropped: Counter[str] = field(default_factory=Counter)
    # LLM이 낸 의견. 코드가 내리기 전의 값이다.
    llm_status: ConditionStatus = ConditionStatus.NEEDS_REVIEW
    # LLM은 MET·NOT_MET을 냈지만 코드가 확인 필요로 내렸는지
    downgraded: bool = False


@cache
def load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def answer_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": sorted(_STATUSES)},
            "reason": {"type": "string"},
            "quotes": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["status", "reason", "quotes"],
        "additionalProperties": False,
    }


def build_user_message(
    condition: ConditionInput,
    profile: Mapping[str, Any],
    passages: Sequence[Passage],
    today: str,
) -> str:
    """LLM에 보내는 사용자 메시지. 학생 정보는 Backend가 보낸 항목 그대로 들어간다."""
    lines = [
        "## 조건",
        f"- 항목: {condition.field}",
        f"- 설명: {normalize_whitespace(condition.description or '') or '없음'}",
        f"- 공고에서 뽑은 구절: {normalize_whitespace(condition.source_quote or '') or '없음'}",
        "",
        "## 학생 정보",
        canonical_profile(profile) if profile else "없음",
        f"오늘 날짜: {today}",
    ]
    limit = _limit_note(condition.field, profile)
    if limit:
        lines += ["", "## 판단 제한", limit]
    lines += ["", "## 원문 조각"]
    for number, passage in enumerate(passages, start=1):
        lines += [f"[조각 {number} · {_place(passage)}]", passage.text, ""]
    return "\n".join(lines).rstrip() + "\n"


def _limit_note(condition_field: str, profile: Mapping[str, Any]) -> str | None:
    """이 조건에 MET·NOT_MET을 낼 수 없을 때 LLM에 알리는 글."""
    if condition_field in CODE_ONLY_FIELDS:
        return (
            "이 조건은 MET이나 NOT_MET으로 판단하지 않는다. 학생의 학과와 거주지는 코드로만 있어 "
            "공고의 학과·지역 이름과 비교할 수 없다. status는 NEEDS_REVIEW로 하고, "
            "reason에는 학생이 무엇을 확인해야 하는지 쓴다."
        )
    if not may_judge(condition_field, profile):
        return (
            "이 조건을 판단할 학생 정보가 없다. status는 NEEDS_REVIEW로 하고, "
            "reason에는 학생이 무엇을 확인해야 하는지 쓴다."
        )
    return None


def _place(passage: Passage) -> str:
    if passage.document_id is None:
        return "본문"
    if passage.page is None:
        return "첨부 문서"
    return f"첨부 문서 · {passage.page}쪽"


def read_answer(
    text: str,
    condition: ConditionInput,
    profile: Mapping[str, Any],
    passages: Sequence[Passage],
) -> Answer:
    """LLM 출력 → 확인한 결과. 출력을 쓸 수 없으면 AnswerError.

    확인된 근거가 하나도 없으면 "근거 없음" 결과다(LLM이 쓴 의견과 이유는 쓰지 않는다).
    """
    status, reason, quotes = _parse(text)
    evidence, dropped = verified_evidence(quotes, passages)
    if not evidence:
        return Answer(fallback_result(condition.condition_id), dropped, status)
    downgraded = status is not ConditionStatus.NEEDS_REVIEW and not may_judge(
        condition.field, profile
    )
    if downgraded:
        # 프롬프트가 막지만, LLM이 어겼을 때를 코드로 막는다.
        # LLM의 이유는 의견을 담고 있어 쓰지 않는다. 쓰지 않을 이유는 검사하지도 않는다.
        # 검사에 걸려 답을 통째로 버리면 확인된 근거까지 잃는다.
        reason = (
            CODE_ONLY_REASON if condition.field in CODE_ONLY_FIELDS else NO_STUDENT_VALUE_REASON
        )
    else:
        reason = _checked_reason(reason)
    result = ConditionResult(
        condition_id=condition.condition_id,
        status=ConditionStatus.NEEDS_REVIEW if downgraded else status,
        reason=reason,
        evidence=evidence,
    )
    return Answer(result, dropped, status, downgraded)


def _parse(text: str) -> tuple[ConditionStatus, str, list[object]]:
    try:
        data = json.loads(text)
    except ValueError:
        raise AnswerError("not_json") from None
    if not isinstance(data, dict):
        raise AnswerError("not_object")
    status, reason, quotes = data.get("status"), data.get("reason"), data.get("quotes")
    if not isinstance(reason, str) or not isinstance(quotes, list):
        raise AnswerError("wrong_shape")
    if not isinstance(status, str) or status not in _STATUSES:
        raise AnswerError("bad_status")
    return _STATUSES[status], reason, quotes


def verified_evidence(
    quotes: Sequence[object], passages: Sequence[Passage]
) -> tuple[list[Evidence], Counter[str]]:
    """조각 안에 글자 그대로 있는 구절만 근거로 만든다. 위치는 그 구절이 든 조각의 것이다.

    버린 구절의 수도 이유별로 돌려준다.
    """
    texts = [passage.normalized for passage in passages]
    evidence: list[Evidence] = []
    dropped: Counter[str] = Counter()
    seen: set[str] = set()
    for raw in quotes:
        if not isinstance(raw, str):
            dropped["not_text"] += 1
            continue
        quote = normalize_whitespace(raw)
        if len(quote.replace(" ", "")) < MIN_QUOTE_CHARS:
            dropped["too_short"] += 1
            continue
        if quote in seen:
            dropped["duplicate"] += 1
            continue
        passage = next(
            (passage for passage, text in zip(passages, texts, strict=True) if quote in text), None
        )
        if passage is None:
            dropped["not_in_passages"] += 1
            continue
        if len(evidence) >= MAX_EVIDENCE:
            dropped["over_limit"] += 1
            continue
        seen.add(quote)
        evidence.append(
            Evidence(
                quote=quote,
                # section은 쓰지 않는다(null).
                source_location=SourceLocation(document_id=passage.document_id, page=passage.page),
            )
        )
    return evidence, dropped


def _checked_reason(reason: str) -> str:
    cleaned = normalize_whitespace(reason)
    if not cleaned:
        raise AnswerError("blank_reason")
    if not _HANGUL.search(cleaned):
        raise AnswerError("reason_not_korean")
    if len(cleaned) > MAX_REASON_CHARS:
        raise AnswerError("reason_too_long")
    return cleaned
