"""인용문이 "선발제외대상" 같은 제외 제목 아래의 항목인지 찾는다.

공고는 "□ 선발제외대상 1) 휴학생, 초과학기생"처럼 제외라는 말을 제목에만 쓰고 항목에는 쓰지 않을
때가 있다. LLM은 항목만 인용하고 설명도 그대로 써서, 화면에는 필요한 조건처럼 보인다.

항목 나누기와 제목 찾기는 period_label의 것을 그대로 쓴다(따로 두면 한쪽만 고쳐져 어긋난다).
여기서는 그 제목이 제외 제목인지만 가린다.

- 제외 제목: 기호·번호·괄호 안 글을 떼고 남은 제목 전체가
  "(선발·지원·지급 같은 말) + 제외·불가·제한·결격 + (대상·자·사유 같은 말)"뿐일 때다.
  "1. 추천자격(기수혜자 제외)", "장학금수혜기간중 휴학불가"처럼 낱말이 있어도 제목 전체가 그
  모양이 아니면 아니다. 자격 조건을 제외로 뒤집는 쪽이 놓치는 쪽보다 나쁘기 때문에 좁게 잡는다.
- 제목의 자리: 인용문이 든 항목의 목록 제목, 또는 같은 항목에서 인용문 바로 앞의 "제목:".
  목록 제목은 인용문이 번호·기호가 붙은 항목일 때만 본다. 기호 없는 줄은 어느 제목에 속하는지
  알기 어렵다.
- 인용문이 여러 곳에 있으면 모든 곳이 제외 제목 아래여야 한다.

낱말 네 개와 제목의 모양은 개발용 공고 60건에서 나온 것이다. 새 공고 34건에는 여기에 걸려
바뀌는 조건이 없어서 새 공고로 검증하지 못했다. "제한"으로 끝나는 제목은 두 묶음 어디에도 없었다.

순수 함수만 둔다. 로그를 남기지 않고 입력을 고치지 않는다.
"""

import re

from src.service.modules.document_analysis.period_label import (
    _MARKER,
    _heading,
    _Item,
    _items,
    _line_text,
)
from src.service.modules.document_analysis.sources import SourceDocument

# 제목에 붙어 무엇에서 빠지는지를 말하는 명사
_SUBJECT = (
    r"(?:장학생|장학금|장학|선발|지원|신청|지급|추천|참여|근로|수혜|자격|대상|심사|선정)"
)
_TITLE = re.compile(
    rf"^(?P<subject>(?:{_SUBJECT}\s*)*)(?P<word>제외|불가|제한|결격)"
    r"(?:\s*(?:대상자?|자|사유|사항|요건|조건|기준))?$"
)
# 혼자서도 제목이 되는 낱말. "불가", "제한"은 앞에 명사가 있어야 제목으로 본다("지원불가").
_STANDALONE = frozenset({"제외", "결격"})

# HWP 변환에서 낱말 사이에 끼는 제어 문자와 사용자 정의 영역 문자
_NOISE = re.compile(r"[\x00-\x1f\x7f-]")
_BRACKETS = ("()", "[]", "<>", "〔〕", "（）")
_BRACKETED = re.compile(r"\([^)]*\)|\[[^\]]*\]|<[^>]*>|〔[^〕]*〕|（[^）]*）")
_NOT_WORD = r"[^0-9A-Za-z가-힣]+"
_SAME_LINE_TITLE = re.compile(r"^(.*?)[:：]\s*$", re.DOTALL)
_UNMARKED_KINDS = frozenset({"nl", "head"})


def exclusion_title_text(raw: str) -> str | None:
    """제목 한 줄이 제외 제목이면 기호를 뗀 제목을, 아니면 None을 돌려준다."""
    text = " ".join(_NOISE.sub(" ", raw).split())
    marker = _MARKER.match(text)
    if marker is not None:
        text = text[marker.end() :]
    if any(text.count(pair[0]) != text.count(pair[1]) for pair in _BRACKETS):
        # "불가)"처럼 괄호가 끊긴 글은 제목이 아니라 앞줄에서 넘어온 조각이다.
        return None
    text = _BRACKETED.sub("", text)
    text = re.sub(rf"^{_NOT_WORD}|{_NOT_WORD}$", "", text)
    found = _TITLE.match(text)
    if found is None:
        return None
    if found["word"] not in _STANDALONE and not found["subject"]:
        return None
    return text


class ExclusionTitles:
    """출처 하나에서 인용문의 제외 제목을 찾는다. 항목 나누기는 처음 쓸 때 한 번만 한다."""

    def __init__(self, source: SourceDocument) -> None:
        self._source = source
        self._outline: tuple[str, list[_Item]] | None = None

    def find(self, quote: str) -> str | None:
        """인용문이 있는 모든 곳이 제외 제목 아래면 그 제목(첫 곳의 것), 아니면 None."""
        parts = quote.split()
        if not parts:
            return None
        text, items = self._outlined()
        # 출처는 줄바꿈이 남아 있고 인용문은 공백이 정리돼 있다. 공백의 종류와 수는 무시하고 찾는다.
        pattern = re.compile(r"\s+".join(re.escape(part) for part in parts))
        titles = [_title_at(text, items, found.start()) for found in pattern.finditer(text)]
        if not titles or any(title is None for title in titles):
            return None
        return titles[0]

    def _outlined(self) -> tuple[str, list[_Item]]:
        if self._outline is None:
            text = _line_text(self._source)
            self._outline = (text, _items(text))
        return self._outline


def _title_at(text: str, items: list[_Item], quote_start: int) -> str | None:
    at = max(index for index, item in enumerate(items) if item.start <= quote_start)
    same_line = _SAME_LINE_TITLE.match(text[items[at].start : quote_start])
    if same_line is not None:
        title = exclusion_title_text(same_line.group(1))
        if title is not None:
            return title
    if items[at].kind in _UNMARKED_KINDS:
        return None
    heading = _heading(items, at)
    if heading is None:
        return None
    return exclusion_title_text(text[heading.start : heading.end])
