"""입력 고르기: 출처별 텍스트에서 LLM에 보낼 조각을 정한다.

조건 추출기는 SelectFn 하나만 안다. 지금은 select_all_sources가 출처 전체를 그대로 넘긴다
(LLM baseline). 분류 모델로 후보 문장만 고르는 방식은 같은 모양의 함수를 만들어 바꿔 끼운다.

조각의 텍스트에는 페이지 표시를 넣지 않는다. 표시가 인용문에 섞이면 원문 대조에서 빠진다.
페이지 번호는 대조 단계(quotes.py)가 출처에서 찾아 정한다.
"""

from collections.abc import Callable
from dataclasses import dataclass

from src.service.modules.document_analysis.sources import AnalysisInput, SourceDocument

# 호출 하나에 넣는 최대 글자 수. 넘는 출처만 나눈다.
MAX_CHARS_PER_CALL = 20_000

_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class ExtractionUnit:
    """LLM 호출 하나의 입력."""

    source: SourceDocument
    # 이 출처를 나눈 조각 중 몇 번째인지(1부터)와 전체 조각 수
    part: int
    total: int
    text: str


SelectFn = Callable[[AnalysisInput], list[ExtractionUnit]]


def select_all_sources(
    analysis_input: AnalysisInput, max_chars: int = MAX_CHARS_PER_CALL
) -> list[ExtractionUnit]:
    """출처 전체를 그대로 넘긴다. 출처 순서(본문, 첨부 순)와 조각 순서를 지킨다."""
    if max_chars <= 0:
        # 0 이하이면 _split_text가 텍스트를 줄이지 못해 끝나지 않는다.
        raise ValueError(f"max_chars는 1 이상이어야 합니다: {max_chars}")
    units: list[ExtractionUnit] = []
    for source in analysis_input.sources:
        texts = _split_source(source, max_chars)
        units.extend(
            ExtractionUnit(source, part, len(texts), text)
            for part, text in enumerate(texts, start=1)
        )
    return units


def _split_source(source: SourceDocument, max_chars: int) -> list[str]:
    """페이지를 순서대로 묶어 max_chars 이하의 조각으로 만든다. 겹치는 부분은 없다."""
    segments: list[str] = []
    for page in source.pages:
        segments.extend(_split_text(page.text, max_chars))

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for segment in segments:
        added = len(segment) + (len(_SEPARATOR) if current else 0)
        if current and size + added > max_chars:
            chunks.append(_SEPARATOR.join(current))
            current, size = [], 0
            added = len(segment)
        current.append(segment)
        size += added
    if current:
        chunks.append(_SEPARATOR.join(current))
    return chunks


def _split_text(text: str, max_chars: int) -> list[str]:
    """max_chars를 넘는 텍스트를 공백 위치에서 자른다. 공백이 없으면 글자 수로 자른다."""
    pieces: list[str] = []
    rest = text.strip()
    while len(rest) > max_chars:
        cut = _last_whitespace(rest, max_chars)
        if cut <= 0:
            cut = max_chars
        pieces.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        pieces.append(rest)
    return pieces


def _last_whitespace(text: str, limit: int) -> int:
    """text[:limit + 1] 안에서 마지막 공백 문자의 위치. 없으면 -1."""
    for index in range(min(limit, len(text) - 1), 0, -1):
        if text[index].isspace():
            return index
    return -1
