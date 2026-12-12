"""신청 기간 구절이 신청 기간 항목에 적힌 것인지 확인한다.

LLM은 신청 기간이 아닌 기간(확인서 제출 기한, 조사 입력 기간)을 고를 때가 있다. 구절이 있는 줄이나
그 목록의 제목에 신청·접수·모집·지원·추천 가운데 하나가 있을 때만 신청 기간으로 본다.

- 항목: 번호(1. 가. 1) (1) ①), 글머리 기호(□ ※ - * o 등), 줄바꿈에서 새 항목이 시작한다.
  본문은 줄바꿈 없이 한 줄로 오기 때문에 줄 대신 항목으로 나눈다.
  날짜 안의 숫자(2026. 9. 4.)는 번호로 보지 않는다. 날짜 앞에 붙은 두 자리 연도(26. 9. 4.)도
  번호로 보지 않는다. 20~39이고 바로 뒤의 날짜에 네 자리 연도가 없을 때만이다.
- 구절이 있는 줄: 구절이 시작하는 항목의 처음부터, 구절이 끝난 뒤 다음 항목 전까지
- 목록의 제목: 번호 항목이면 같은 종류의 1번 항목 바로 앞 항목,
  번호가 없으면 앞쪽에서 가장 가까운 다른 종류의 항목

공고 60건의 결과를 보고 정한 규칙이다. 새 공고 34건으로 검증한 뒤 두 자리 연도 처리를 더했고,
더한 부분은 새 공고로 다시 검증하지 못했다. 표나 포스터처럼 항목 이름과 날짜가
다른 줄에 있고 제목으로도 이어지지 않으면 실제 신청 기간도 통과하지 못한다.

순수 함수만 둔다. 로그를 남기지 않고 입력을 고치지 않는다.
"""

import re
from dataclasses import dataclass

from src.service.modules.document_analysis.period import SHORT_YEARS, date_spans
from src.service.modules.document_analysis.sources import SourceDocument, normalize_whitespace

# 낱말은 이 다섯 개에서 늘리지 않는다.
LABEL_WORDS = re.compile("신청|접수|모집|지원|추천")

_ORDER = "가나다라마바사아자차카타파하"
_SYMBOLS = "□■▣▢◇◆○●◦❍❐▪￭•※☞★▶▷◎◯"
_MARKER = re.compile(
    # 앞이 공백이거나 줄의 처음일 때만 번호·붙임표로 본다("3.5", "2026-2학기"는 아니다).
    r"(?:(?<=\s)|^)(?:"
    r"(?P<num>\d{1,2})\.(?!\d)"
    rf"|(?P<han>[{_ORDER}])\.(?!\d)"
    r"|\(?(?P<pnum>\d{1,2})\)"
    rf"|\(?(?P<phan>[{_ORDER}])\)"
    r"|(?P<dash>[-*o])(?=\s)"
    r")"
    r"|(?P<circ>[①-⑳])|(?P<roman>[Ⅰ-Ⅹ])"
    # 뒤의 두 범위는 HWP가 글머리 기호로 쓰는 사용자 정의 영역 문자다.
    rf"|(?P<sym>[{_SYMBOLS}-\U000f0000-\U000ffffd])"
    r"|(?P<nl>\n)",
    re.MULTILINE,
)
_DIGIT_KINDS = frozenset({"num", "pnum"})
_HANGUL_KINDS = frozenset({"han", "phan"})
# 글머리 기호는 글자가 다르면 다른 종류의 목록이다("□" 아래의 "-").
_PER_CHARACTER_KINDS = frozenset({"dash", "sym"})
# 날짜 앞의 "26."을 연도로 볼 범위(2020~2039년). 13~19는 목록 번호일 수 있어 넣지 않는다.
_FULL_YEAR = re.compile(r"20\d{2}")


@dataclass(frozen=True)
class _Item:
    start: int
    end: int
    # 표지의 종류. 같은 목록의 항목은 종류가 같다.
    kind: str
    # 번호가 있는 표지의 순번(1부터). 글머리 기호·줄바꿈은 None
    number: int | None


def has_application_label(source: SourceDocument, quote: str) -> bool:
    """구절이 있는 줄이나 그 목록의 제목에 낱말이 있는지.

    구절이 여러 곳에 있으면 한 곳만 맞아도 된다. 구절을 출처에서 찾지 못하면 False다(틀린 날짜보다
    비우는 쪽을 고른다).
    """
    parts = quote.split()
    if not parts:
        return False
    text = _line_text(source)
    items = _items(text)
    # 출처는 줄바꿈이 남아 있고 구절은 공백이 정리돼 있다. 공백의 종류와 수는 무시하고 찾는다.
    pattern = re.compile(r"\s+".join(re.escape(part) for part in parts))
    return any(
        _is_labeled(text, items, found.start(), found.end()) for found in pattern.finditer(text)
    )


def split_into_items(text: str) -> list[tuple[int, int, str]]:
    """글을 항목으로 나눈 위치(시작, 끝, 표지의 종류). 항목은 글 전체를 빈틈없이 덮는다.

    색인용 chunk 나누기(condition_analysis/chunker.py)가 같은 항목 경계를 쓴다.
    """
    return [(item.start, item.end, item.kind) for item in _items(text)]


def _line_text(source: SourceDocument) -> str:
    """줄바꿈은 남기고 줄 안의 공백만 정리한 글. 빈 줄은 빼고 페이지는 줄바꿈으로 잇는다."""
    lines = (
        normalize_whitespace(line) for page in source.pages for line in page.text.splitlines()
    )
    return "\n".join(line for line in lines if line)


def _items(text: str) -> list[_Item]:
    dates = date_spans(text)
    date_starts = frozenset(start for start, _ in dates)
    markers: list[tuple[int, int, str, int | None]] = []
    for found in _MARKER.finditer(text):
        kind = found.lastgroup or ""
        mark = found.group(kind)
        if kind in _DIGIT_KINDS and any(start <= found.start(kind) < end for start, end in dates):
            continue
        if kind == "num" and _is_short_year(text, int(mark), found.end(), date_starts):
            continue
        number = None
        if kind in _DIGIT_KINDS:
            number = int(mark)
        elif kind in _HANGUL_KINDS:
            number = _ORDER.index(mark) + 1
        elif kind == "circ":
            number = ord(mark) - ord("①") + 1
        if kind in _PER_CHARACTER_KINDS:
            kind = f"{kind}:{mark}"
        markers.append((found.start(), found.end(), kind, number))

    # 줄바꿈 바로 뒤에 표지가 오면 그 표지가 항목의 시작이다. 줄바꿈은 경계로 세지 않는다.
    kept = [
        marker
        for index, marker in enumerate(markers)
        if not (
            marker[2] == "nl"
            and index + 1 < len(markers)
            and not text[marker[1] : markers[index + 1][0]].strip()
        )
    ]
    items: list[_Item] = []
    if not kept or kept[0][0] > 0:
        # 첫 표지 앞의 글. 표지가 없는 글은 전체가 한 항목이다.
        items.append(_Item(0, kept[0][0] if kept else len(text), "head", None))
    for index, (start, _, kind, number) in enumerate(kept):
        end = kept[index + 1][0] if index + 1 < len(kept) else len(text)
        items.append(_Item(start, end, kind, number))
    return items


def _is_short_year(text: str, number: int, after: int, date_starts: frozenset[int]) -> bool:
    """"26. 9. 1.(화)"의 26처럼 날짜 앞에 붙은 두 자리 연도인지. after는 "26." 바로 뒤의 위치다.

    "26. 9. 1."처럼 점으로 이어진 모양은 날짜 파서가 연도까지 한 날짜로 읽으므로 여기까지 오지
    않는다(날짜 안의 숫자는 번호로 보지 않는다). 여기서 걸리는 것은 "26. 9월 1일"처럼 파서가 연도로
    읽지 않는 모양이다. 그대로 두면 "26."이 목록 번호가 되어 구절이 항목 이름에서 떨어져 나간다.
    """
    if number not in SHORT_YEARS:
        return False
    start = after
    while start < len(text) and text[start] == " ":
        start += 1
    return start in date_starts and _FULL_YEAR.match(text, start) is None


def _is_labeled(text: str, items: list[_Item], quote_start: int, quote_end: int) -> bool:
    at = max(index for index, item in enumerate(items) if item.start <= quote_start)
    # 구절 안에 표지처럼 보이는 글자("~ 12. 8. - 2차")가 있어도 줄은 구절이 끝난 뒤에 끊는다.
    line_end = next((item.start for item in items[at + 1 :] if item.start >= quote_end), len(text))
    if LABEL_WORDS.search(text, items[at].start, line_end):
        return True
    heading = _heading(items, at)
    return heading is not None and LABEL_WORDS.search(text, heading.start, heading.end) is not None


def _heading(items: list[_Item], at: int) -> _Item | None:
    """items[at]이 속한 목록의 제목 항목. 없으면 None."""
    kind, number = items[at].kind, items[at].number
    if number is not None:
        # 같은 번호 목록의 1번 항목까지 거슬러 올라간다. 그 바로 앞 항목이 목록의 제목이다.
        first = at
        while first >= 0 and not (items[first].kind == kind and items[first].number == 1):
            first -= 1
        if first >= 1:
            return items[first - 1]
        if first == 0:
            return None
    for index in range(at - 1, -1, -1):
        if items[index].kind != kind:
            return items[index]
    return None
