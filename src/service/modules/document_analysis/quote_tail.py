"""인용문이 원문에서 놓인 자리의 바로 뒤 글을 찾는다.

LLM은 "대한민국 국적 보유자(복수국적자 지원 가능)"에서 앞부분만 인용할 때가 있다. 후처리는 조건의
인용문과 설명만 보므로, 잘려 나간 단서를 볼 수 없다. 이 모듈이 그 자리를 원문에서 다시 찾아 뒤에
붙은 글을 돌려주고, 판단은 postprocess가 한다.

"바로 뒤"는 아래까지다.
- 인용문 바로 뒤가 여는 괄호면 닫는 괄호까지(줄이 바뀌어도 잇는다. BRACKET_TAIL_LENGTH자 안에서)
- 그 뒤로 같은 줄의 TAIL_LENGTH자. 문장이나 항목이 끝나면 거기서 끊는다. 끝난 자리 뒤가 ※·"단,"·
  "다만"·괄호로 시작하면 앞 문장에 붙은 단서로 보고 이어서 읽는다.
- 인용문이 줄 끝에서 끝났으면, 다음 줄이 그런 단서로 시작할 때 그 줄

본문은 줄바꿈 없이 항목이 한 줄에 이어진 글이 많다. 경계에서 끊지 않으면 다음 문장의 글을 앞
조건의 단서로 읽는다. 경계를 못 찾아 다른 항목의 글이 조금 섞이더라도, 이 글은 값 조건을 낮추는
쪽으로만 쓰므로 틀려도 확인 필요가 된다.

first_clause는 뒤 글의 첫 마디(붙은 단서나 쉼표·마침표가 시작하기 전까지)다.
"외국인| 유학생 제외"처럼 제외 표지가 국적 낱말에 바로 이어진 경우와,
"대한민국 국적의 재학생| ※ 신·편입생 제외"처럼 다른 조건의 단서인 경우를 가르는 데 쓴다.

인용문이 여러 곳에 있으면 곳마다 하나씩 돌려준다. 찾는 방법은 exclusion_title과 같다(공백의
종류와 수는 무시).

순수 함수만 둔다. 로그를 남기지 않고 입력을 고치지 않는다.
"""

import re

from src.service.modules.document_analysis.period_label import _line_text
from src.service.modules.document_analysis.sources import SourceDocument

TAIL_LENGTH = 40
BRACKET_TAIL_LENGTH = 120

_CLOSING = {"(": ")", "（": "）", "[": "]", "〔": "〕"}
# 앞 줄에 붙는 단서가 시작하는 모양
_NOTE_START = re.compile(r"[(（\[〔※*＊]|단[,\s]|다만")
# 첫 마디가 끝나는 자리: 붙은 단서가 시작하거나 쉼표·마침표·세미콜론
_CLAUSE_END = re.compile(r"[(（\[〔※*＊,，.。;]|(?<![가-힣])단[,\s]|다만")
# 문장 끝(마침표 + 공백)과 한 줄에 이어진 목록의 다음 항목 기호
_BOUNDARY = re.compile(r"[.。]\s+|\s+[-–•○ㅇ□■▶◦❍]\s+|\s+[①-⑳]|\s+\d{1,2}[.)]\s")


class QuoteTails:
    """출처 하나에서 인용문 바로 뒤의 글을 찾는다. 줄 글은 처음 쓸 때 한 번만 만든다."""

    def __init__(self, source: SourceDocument) -> None:
        self._source = source
        self._text: str | None = None

    def find(self, quote: str) -> tuple[str, ...]:
        """인용문이 있는 곳마다 그 뒤의 글. 인용문이 비었거나 원문에 없으면 빈 튜플."""
        parts = quote.split()
        if not parts:
            return ()
        if self._text is None:
            self._text = _line_text(self._source)
        pattern = re.compile(r"\s+".join(re.escape(part) for part in parts))
        return tuple(_tail(self._text, found.end()) for found in pattern.finditer(self._text))


def first_clause(tail: str) -> str:
    """뒤 글의 첫 마디. 뒤 글이 단서(괄호, ※, "단,")로 시작하면 빈 문자열이다."""
    found = _CLAUSE_END.search(tail)
    return tail if found is None else tail[: found.start()]


def _tail(text: str, start: int) -> str:
    line_end = _line_end(text, start)
    if not text[start:line_end].strip() and line_end < len(text):
        # 인용문이 줄 끝에서 끝났다. 다음 줄이 단서로 시작할 때만 그 줄을 본다.
        next_start = line_end + 1
        if _NOTE_START.match(text, next_start) is None:
            return ""
        start = next_start
    bracket_end = _bracket_end(text, start)
    rest = text[bracket_end : min(_line_end(text, bracket_end), bracket_end + TAIL_LENGTH)]
    return text[start:bracket_end] + _until_boundary(rest)


def _bracket_end(text: str, start: int) -> int:
    """start 바로 뒤(공백은 건너뛴다)가 여는 괄호면 닫는 괄호 다음 자리, 아니면 start."""
    opening = start
    while text[opening : opening + 1] == " ":
        opening += 1
    closing = _CLOSING.get(text[opening : opening + 1])
    if closing is None:
        return start
    close_at = text.find(closing, opening, opening + BRACKET_TAIL_LENGTH)
    return start if close_at == -1 else close_at + 1


def _until_boundary(text: str) -> str:
    for found in _BOUNDARY.finditer(text):
        if _NOTE_START.match(text, found.end()) is None:
            return text[: found.start()]
    return text


def _line_end(text: str, start: int) -> int:
    found = text.find("\n", start)
    return len(text) if found == -1 else found
