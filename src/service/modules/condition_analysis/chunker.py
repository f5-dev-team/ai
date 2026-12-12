"""공고 원문을 색인용 chunk로 나눈다.

출처(본문, 첨부) → 페이지 → 항목 → chunk

- 항목 경계는 신청 기간 확인(period_label.py)과 같은 규칙으로 찾는다: 번호, 글머리 기호, 줄바꿈.
  본문은 줄바꿈 없이 한 줄로 오기 때문에 줄 대신 항목으로 나눈다.
- 이어진 항목을 TARGET_CHARS까지 한 chunk에 담는다. 단서·예외 문장이 조건과 같은 chunk에 있게
  하려는 것이다. 그 출처의 가장 바깥 목록(처음 나온 표지 종류)의 새 항목에서는 chunk를 새로
  시작한다.
- 항목 하나가 MAX_CHARS보다 길면 문장 끝이나 공백에서 자른다.
- 페이지를 넘겨 합치지 않는다. chunk마다 출처와 페이지를 알아야 근거의 위치를 적을 수 있다.

chunk의 text는 원문에서 잘라 낸 그대로다(공백만 정리). 제목 같은 글을 덧붙이지 않는다. 덧붙이면
원문에 없는 구절이 인용문 대조를 통과할 수 있다. 그 chunk가 속한 제목은 heading에 따로 둔다.

순수 함수만 둔다. 로그를 남기지 않고 입력을 고치지 않는다.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from src.service.modules.document_analysis.period_label import split_into_items
from src.service.modules.document_analysis.sources import SourceDocument, normalize_whitespace

# 이 길이를 넘기기 전에 chunk를 끊는다(글자 수).
TARGET_CHARS = 700
# 항목 하나가 이보다 길면 항목 안에서 자른다.
MAX_CHARS = 1200
# 바깥 목록의 새 항목이 와도, 지금 chunk가 이보다 짧으면 끊지 않고 이어 담는다.
MIN_CHARS = 200
# 제목으로 보관하는 글의 최대 길이
HEADING_CHARS = 80

# 줄바꿈과 표지 없는 글은 목록의 층을 알려 주지 않는다.
_PLAIN_KINDS = frozenset({"nl", "head"})
_SENTENCE_END = re.compile(r"(?<=[.!?。])\s+|(?<=다\.)\s*")


@dataclass(frozen=True)
class Chunk:
    # 본문이면 None, 첨부면 요청에서 받은 documentId
    document_id: str | None
    # PDF의 페이지 번호(1부터). 본문·HWP는 None
    page: int | None
    # 공고 안에서의 순서(0부터). 출처 순서, 페이지 순서, 글 순서를 따른다.
    order: int
    # 원문 조각. 줄 안의 공백은 정리돼 있고 줄바꿈은 남아 있다.
    text: str
    # 이 chunk가 속한 바깥 목록 항목의 첫머리. 없으면 빈 문자열
    heading: str = ""


def split_sources(sources: Iterable[SourceDocument]) -> list[Chunk]:
    """출처들을 chunk로 나눈다. 글이 없는 페이지는 건너뛴다."""
    chunks: list[Chunk] = []
    for source in sources:
        pages = [(page.page, _line_text(page.text)) for page in source.pages]
        top_kind = _top_kind(text for _, text in pages)
        heading = ""
        for page_number, text in pages:
            # 본문은 페이지가 없다. 첨부도 페이지를 모르면 None이다.
            page = page_number if source.document_id is not None else None
            # 페이지 끝의 제목은 다음 페이지로 이어진다.
            pieces, heading = _split_page(text, top_kind, heading)
            for piece, piece_heading in pieces:
                chunks.append(Chunk(source.document_id, page, len(chunks), piece, piece_heading))
    return chunks


def _line_text(text: str) -> str:
    """줄바꿈은 남기고 줄 안의 공백만 정리한다. 빈 줄은 뺀다."""
    lines = (normalize_whitespace(line) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _top_kind(texts: Iterable[str]) -> str | None:
    """그 출처에서 처음 나온 표지의 종류. 가장 바깥 목록으로 본다."""
    for text in texts:
        for _, _, kind in split_into_items(text):
            if kind not in _PLAIN_KINDS:
                return kind
    return None


def _split_page(text: str, top_kind: str | None, heading: str) -> tuple[list[tuple[str, str]], str]:
    """페이지 하나를 (chunk 글, 제목) 목록으로 나눈다. 이 페이지가 끝났을 때의 제목도 돌려준다.

    heading은 앞 페이지에서 이어진 제목이다.

    chunk는 이어진 항목들의 처음부터 끝까지를 원문에서 그대로 잘라 낸 것이다. 항목을 따로 잘라 다시
    이어 붙이지 않는다. "자격①재학생"처럼 항목 사이에 공백이 없는 글에 공백이 끼어들면, 그 자리에
    걸친 구절이 원문과 달라진다.
    """
    pieces: list[tuple[str, str]] = []
    # 지금 담고 있는 chunk의 범위와 제목. 비어 있으면 chunk_start가 None이다.
    chunk_start: int | None = None
    chunk_end = 0
    chunk_heading = heading

    def flush() -> None:
        nonlocal chunk_start
        if chunk_start is not None:
            piece = text[chunk_start:chunk_end].strip()
            if piece:
                pieces.append((piece, chunk_heading))
        chunk_start = None

    for start, end, kind in split_into_items(text):
        item = text[start:end].strip()
        if not item:
            continue
        is_top = kind == top_kind
        length = 0 if chunk_start is None else chunk_end - chunk_start
        if chunk_start is not None and (
            length + len(item) > TARGET_CHARS or (is_top and length >= MIN_CHARS)
        ):
            flush()
        if is_top:
            heading = _heading_of(item)
        if len(item) > MAX_CHARS:
            flush()
            pieces.extend((part, heading) for part in _split_long(item))
            continue
        if chunk_start is None:
            chunk_start = start
            chunk_heading = heading
        chunk_end = end
    flush()
    return pieces, heading


def _heading_of(item: str) -> str:
    first_line = item.split("\n", 1)[0]
    return first_line[:HEADING_CHARS]


def _split_long(text: str) -> list[str]:
    """MAX_CHARS보다 긴 항목을 자른다. 문장 끝, 없으면 공백, 그것도 없으면 글자 수로 자른다."""
    parts: list[str] = []
    rest = text
    while len(rest) > MAX_CHARS:
        window = rest[:MAX_CHARS]
        cut = max((found.end() for found in _SENTENCE_END.finditer(window)), default=0)
        if cut < MAX_CHARS // 2:
            space = max(window.rfind(" "), window.rfind("\n"))
            cut = space + 1 if space >= MAX_CHARS // 2 else MAX_CHARS
        parts.append(rest[:cut].strip())
        rest = rest[cut:]
    if rest.strip():
        parts.append(rest.strip())
    return [part for part in parts if part]
