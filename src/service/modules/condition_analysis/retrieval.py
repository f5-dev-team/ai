"""조건마다 LLM에 보여 줄 공고 원문 조각을 고른다.

조건 → (인용문이 든 조각) + (뜻이 가까운 조각) → 조각 목록

- 조건의 sourceQuote가 든 chunk는 항상 넣는다. 조건 추출 때 그 구절에서 조건이 나왔다.
- 인용문이 chunk 두세 개에 걸쳐 있으면 그 이웃 chunk들을 이어 조각 하나로 만든다.
  이을 때 사이에 공백을 둘지는 인용문이 실제로 맞는 쪽으로 정한다. 원문에 없는 공백이 끼어들면
  그 자리에 걸친 구절이 Backend의 본문 대조에서 떨어진다.
- 나머지는 벡터 검색으로 채운다. 요청의 조건 전체를 임베딩 호출 한 번으로 찾는다.
  검색이 실패하면 인용문이 든 조각만으로 진행한다.

로그에는 수와 오류의 종류만 남긴다.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Protocol

from src.service.modules.condition_analysis.chunker import Chunk
from src.service.modules.condition_analysis.embedding import EmbeddingError
from src.service.modules.condition_analysis.schemas import ConditionInput
from src.service.modules.document_analysis.sources import normalize_whitespace

logger = logging.getLogger(__name__)

# 조건 하나에 벡터 검색으로 가져오는 chunk 수
VECTOR_LIMIT = 4
# 조건 하나에 LLM에 보여 주는 조각의 최대 수
MAX_PASSAGES = 5
# 같은 인용문이 여러 곳(본문과 첨부)에 있을 때 넣는 조각의 최대 수
MAX_QUOTE_PASSAGES = 2
# 인용문이 걸칠 수 있다고 보는 이웃 chunk의 최대 수
MAX_SPAN = 3


@dataclass(frozen=True)
class Passage:
    """LLM에 보여 주는 원문 조각. chunk 하나이거나, 이어 붙인 이웃 chunk들이다."""

    # 본문이면 None
    document_id: str | None
    page: int | None
    # 이 조각을 이루는 chunk의 순서들
    orders: tuple[int, ...]
    # 원문 그대로의 글(줄바꿈 포함)
    text: str

    @property
    def normalized(self) -> str:
        """인용문 대조에 쓰는 글. Backend가 본문을 대조할 때와 같은 공백 규칙이다."""
        return normalize_whitespace(self.text)


class ChunkSource(Protocol):
    def chunks(self, scholarship_id: str, scholarship_version: int) -> list[Chunk]: ...

    def search(
        self,
        scholarship_id: str,
        scholarship_version: int,
        queries: Sequence[str],
        limit: int,
        timeout: float | None = None,
    ) -> list[list[Chunk]]: ...


def select_passages(
    source: ChunkSource,
    scholarship_id: str,
    scholarship_version: int,
    conditions: Sequence[ConditionInput],
    search_timeout: float | None = None,
) -> dict[str, list[Passage]]:
    """조건마다 보여 줄 조각. 조각을 하나도 찾지 못한 조건은 빈 목록이다."""
    if not conditions:
        return {}
    chunks = source.chunks(scholarship_id, scholarship_version)
    normalized = [normalize_whitespace(chunk.text) for chunk in chunks]
    quoted = {
        condition.condition_id: _quote_passages(chunks, normalized, condition.source_quote)
        for condition in conditions
    }
    nearest = _search(source, scholarship_id, scholarship_version, conditions, search_timeout)
    return {
        condition.condition_id: _merge(
            quoted[condition.condition_id], nearest.get(condition.condition_id, [])
        )
        for condition in conditions
    }


def _quote_passages(
    chunks: Sequence[Chunk], normalized: Sequence[str], quote: str | None
) -> list[Passage]:
    """인용문이 든 조각. chunk 하나에 들어 있지 않으면 이웃 chunk를 이어서 찾는다."""
    wanted = normalize_whitespace(quote or "")
    if not wanted:
        return []
    singles = [
        _single(chunk) for chunk, text in zip(chunks, normalized, strict=True) if wanted in text
    ]
    if singles:
        return singles[:MAX_QUOTE_PASSAGES]
    for size in range(2, MAX_SPAN + 1):
        for start in range(len(chunks) - size + 1):
            run = chunks[start : start + size]
            if not _same_place(run):
                continue
            passage = _joined(run, normalized[start : start + size], wanted)
            if passage is not None:
                return [passage]
    return []


def _same_place(run: Sequence[Chunk]) -> bool:
    first = run[0]
    return all(
        (chunk.document_id, chunk.page) == (first.document_id, first.page)
        and chunk.order == first.order + offset
        for offset, chunk in enumerate(run)
    )


def _joined(run: Sequence[Chunk], normalized: Sequence[str], wanted: str) -> Passage | None:
    """이웃 chunk를 이어 인용문이 나오면 그 조각. chunk 사이는 원문에서 공백이거나 붙어 있다."""
    for joiners in product((" ", ""), repeat=len(run) - 1):
        text = normalized[0]
        for joiner, part in zip(joiners, normalized[1:], strict=True):
            text += joiner + part
        if wanted not in text:
            continue
        raw = run[0].text
        for joiner, chunk in zip(joiners, run[1:], strict=True):
            raw += ("\n" if joiner else "") + chunk.text
        first = run[0]
        return Passage(first.document_id, first.page, tuple(chunk.order for chunk in run), raw)
    return None


def _single(chunk: Chunk) -> Passage:
    return Passage(chunk.document_id, chunk.page, (chunk.order,), chunk.text)


def _search(
    source: ChunkSource,
    scholarship_id: str,
    scholarship_version: int,
    conditions: Sequence[ConditionInput],
    timeout: float | None,
) -> dict[str, list[Chunk]]:
    """조건마다 뜻이 가까운 chunk. 검색이 실패하면 빈 결과로 진행한다."""
    asked = [(condition.condition_id, _query(condition)) for condition in conditions]
    asked = [(condition_id, query) for condition_id, query in asked if query]
    if not asked:
        return {}
    try:
        found = source.search(
            scholarship_id,
            scholarship_version,
            [query for _, query in asked],
            VECTOR_LIMIT,
            timeout,
        )
    except Exception as exc:
        # 오류 메시지에는 조건 설명이 섞일 수 있어 종류만 남긴다.
        error_type = exc.error_type if isinstance(exc, EmbeddingError) else type(exc).__name__
        logger.warning(
            "조건 검색 실패 scholarshipId=%s version=%s queries=%d errorType=%s",
            scholarship_id,
            scholarship_version,
            len(asked),
            error_type,
        )
        return {}
    return {condition_id: chunks for (condition_id, _), chunks in zip(asked, found, strict=True)}


def _query(condition: ConditionInput) -> str:
    """검색에 쓰는 글. 조건 설명과 인용문을 함께 쓴다."""
    parts = [normalize_whitespace(condition.description or "")]
    quote = normalize_whitespace(condition.source_quote or "")
    if quote and quote not in parts[0]:
        parts.append(quote)
    return "\n".join(part for part in parts if part)


def _merge(quoted: Sequence[Passage], nearest: Sequence[Chunk]) -> list[Passage]:
    """인용문이 든 조각을 먼저 잡고, 남은 자리를 가까운 chunk로 채운다. 글 순서대로 돌려준다."""
    passages = list(quoted)
    covered = {order for passage in passages for order in passage.orders}
    for chunk in nearest:
        if len(passages) >= MAX_PASSAGES:
            break
        if chunk.order in covered:
            continue
        covered.add(chunk.order)
        passages.append(_single(chunk))
    return sorted(passages, key=lambda passage: passage.orders[0])
