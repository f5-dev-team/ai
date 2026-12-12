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
chunk 사이에 원문에 있던 글(공백, 줄바꿈, 또는 없음)은 gap에 둔다. 이웃 chunk를 이을 때 이 값을
쓰면 원문과 같은 글이 된다.

순수 함수만 둔다. 로그를 남기지 않고 입력을 고치지 않는다.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from src.service.modules.document_analysis.period_label import split_into_items
from src.service.modules.document_analysis.sources import SourceDocument, collapse_whitespace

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
# 줄을 나누는 문자. Backend의 공백 규칙이 공백으로 보는 문자 가운데서만 고른다.
# str.splitlines()는 \x1c~\x1e와 \x85에서도 줄을 나누는데, Backend는 이 문자들을 그대로 둔다.
# 거기서 줄을 나누면 원문에 없는 공백이 생겨, Backend가 받지 않는 구절이 대조를 통과한다.
_LINE_BREAK = re.compile("[\n\r\x0b\f\u2028\u2029]+")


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
    # 원문에서 바로 앞 chunk의 끝과 이 chunk의 시작 사이에 있던 글. 공백이나 줄바꿈이고, 낱말
    # 안에서 잘렸으면 빈 문자열이다. 그 출처·페이지의 첫 chunk도 빈 문자열이다.
    # None이면 모른다(이 값을 저장하기 전에 만든 색인). 그런 chunk는 이웃과 잇지 않는다.
    gap: str | None = None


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
            ranges, heading = _split_page(text, top_kind, heading)
            previous_end: int | None = None
            for start, end, piece_heading in ranges:
                # 앞 chunk와의 사이에 있던 글을 그대로 적어 둔다. 이을 때 추측하지 않으려는 것이다.
                gap = "" if previous_end is None else text[previous_end:start]
                chunks.append(
                    Chunk(
                        source.document_id, page, len(chunks), text[start:end], piece_heading, gap
                    )
                )
                previous_end = end
    return chunks


def _line_text(text: str) -> str:
    """줄바꿈은 남기고 줄 안의 공백만 정리한다. 빈 줄은 뺀다.

    줄 나누기와 공백 정리 모두 Backend가 공백으로 보는 문자만 건드린다. 그래야 여기서 만든 글을
    Backend 규칙으로 정리한 것이 원문을 Backend 규칙으로 정리한 것과 같다.
    """
    lines = (collapse_whitespace(line).strip(" ") for line in _LINE_BREAK.split(text))
    return "\n".join(line for line in lines if line)


def _top_kind(texts: Iterable[str]) -> str | None:
    """그 출처에서 처음 나온 표지의 종류. 가장 바깥 목록으로 본다."""
    for text in texts:
        for _, _, kind in split_into_items(text):
            if kind not in _PLAIN_KINDS:
                return kind
    return None


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    """범위의 앞뒤 공백을 뺀 범위. text[start:end].strip()이 원문의 어디인지 알려 준다."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _split_page(
    text: str, top_kind: str | None, heading: str
) -> tuple[list[tuple[int, int, str]], str]:
    """페이지 하나를 (시작, 끝, 제목) 목록으로 나눈다. 이 페이지가 끝났을 때의 제목도 돌려준다.

    시작과 끝은 text 안의 위치이고, chunk의 글은 text[시작:끝]이다. heading은 앞 페이지에서
    이어진 제목이다.

    chunk는 이어진 항목들의 처음부터 끝까지를 원문에서 그대로 잘라 낸 것이다. 항목을 따로 잘라 다시
    이어 붙이지 않는다. "자격①재학생"처럼 항목 사이에 공백이 없는 글에 공백이 끼어들면, 그 자리에
    걸친 구절이 원문과 달라진다.
    """
    pieces: list[tuple[int, int, str]] = []
    # 지금 담고 있는 chunk의 범위와 제목. 비어 있으면 chunk_start가 None이다.
    chunk_start: int | None = None
    chunk_end = 0
    chunk_heading = heading

    def flush() -> None:
        nonlocal chunk_start
        if chunk_start is not None:
            piece_start, piece_end = _trimmed(text, chunk_start, chunk_end)
            if piece_start < piece_end:
                pieces.append((piece_start, piece_end, chunk_heading))
        chunk_start = None

    for start, end, kind in split_into_items(text):
        item_start, item_end = _trimmed(text, start, end)
        item = text[item_start:item_end]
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
            pieces.extend(
                (part_start, part_end, heading)
                for part_start, part_end in _split_long(text, item_start, item_end)
            )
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


def _split_long(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """MAX_CHARS보다 긴 항목 text[start:end]를 자른 범위들.

    문장 끝, 없으면 공백, 그것도 없으면 글자 수로 자른다.
    """
    parts: list[tuple[int, int]] = []
    while end - start > MAX_CHARS:
        window = text[start : start + MAX_CHARS]
        cut = max((found.end() for found in _SENTENCE_END.finditer(window)), default=0)
        if cut < MAX_CHARS // 2:
            space = max(window.rfind(" "), window.rfind("\n"))
            cut = space + 1 if space >= MAX_CHARS // 2 else MAX_CHARS
        parts.append(_trimmed(text, start, start + cut))
        start += cut
    parts.append(_trimmed(text, start, end))
    return [(part_start, part_end) for part_start, part_end in parts if part_start < part_end]
