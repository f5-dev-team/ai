"""신청 기간 구절에서 시작일과 마감일을 계산한다.

구절(공고에서 글자 그대로 옮긴 것) → 날짜 토큰 → 시작·마감 역할 → 연도 → ApplicationPeriod

틀린 날짜보다 null이 낫다. Backend는 마감일이 지나면 그 공고를 마감으로 표시한다. 읽기 애매하면
날짜는 비우고 원문(text)만 남긴다.

연도를 정하는 순서
1. 구절에 적힌 연도("2026.", "2026년", "’26.", "26. 3. 2."의 26)
2. 범위에서 한쪽에만 연도가 있으면 다른 쪽은 그 연도를 따른다. 마감이 시작보다 앞서면 다음 해
3. 게시일의 연도. 날짜의 월이 게시월보다 앞서면 다음 해
4. 게시일이 없으면 제목(없으면 본문)에 적힌 연도와 그 전 해 가운데, 구절의 요일이 맞는 해
   (제목은 "2027년 장학생"인데 접수는 2026년 10월인 공고가 있다)
   - 구절에 요일이 없으면 연도를 확인할 방법이 없으므로 쓰지 않는다
5. 정하지 못하면 날짜는 null

순수 함수만 둔다. 로그를 남기지 않고 입력을 고치지 않는다.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

# 두 날짜 사이가 이보다 길면 한 기간으로 보지 않는다(시각, 요일, 공백 정도만 들어간다).
MAX_GAP_CHARS = 30

_APOSTROPHE = r"[’‘'`´′]"
# 작은따옴표 없이 적은 두 자리 연도("26. 3. 2.")로 읽는 범위. 20~39는 월이 될 수 없는 수다.
# 바로 뒤에 월과 일이 점으로 이어질 때만 연도로 본다. period_label.py도 같은 범위를 쓴다.
SHORT_YEARS = range(20, 40)
_SHORT_YEAR = "|".join(str(year) for year in SHORT_YEARS)
_WEEKDAYS = "월화수목금토일"  # date.weekday() 순서(월요일 0)
_WEEKDAY = rf"(?:\s*[(（\[]\s*(?P<weekday>[{_WEEKDAYS}])(?:요일)?\s*[)）\]])?"
_DATE = re.compile(
    rf"""
    (?<![\d.:/])                    # 다른 숫자의 가운데에서 시작하지 않는다
    (?:
        # 2026년 12월 1일, ’26년 12월 1일, 12월 1일
        (?:(?P<ky>20\d{{2}})\s*년\s*|{_APOSTROPHE}\s*(?P<kyy>\d{{2}})\s*년\s*)?
        (?P<km>\d{{1,2}})\s*월\s*(?P<kd>\d{{1,2}})\s*일
      |
        # 2026-12-01 (하이픈은 4자리 연도가 있을 때만 날짜로 본다)
        (?P<iy>20\d{{2}})\s*-\s*(?P<im>\d{{1,2}})\s*-\s*(?P<id>\d{{1,2}})
      |
        # 2026. 12. 1., ’26.12.1., 26. 12. 1., 12.1., 12/1
        (?:
            (?P<ny>20\d{{2}})\s*[./]\s*
          | {_APOSTROPHE}\s*(?P<nyy>\d{{2}})\s*[./]\s*
          | (?P<nby>{_SHORT_YEAR})\s*\.\s*(?=\d{{1,2}}\s*\.\s*\d)
        )?
        (?P<nm>\d{{1,2}})\s*[./]\s*(?P<nd>\d{{1,2}})
    )
    (?!\d)
    \s*\.?
    {_WEEKDAY}
    """,
    re.VERBOSE,
)
# "12월 1일(월) ~ 5일(금)", "12.1.(월) ~ 5.(금)"처럼 마감에 일만 적은 모양.
# "~ 3일간", "~ 7일 이내"는 날짜가 아니라 기간의 길이다.
_DAY_ONLY_END = re.compile(
    rf"\s*(?:부터)?\s*[~∼～〜\-–—]\s*(?P<day>\d{{1,2}})\s*"
    rf"(?:일(?!간|\s*(?:이내|동안|전|후))|\.(?=\s*[(（\[])){_WEEKDAY}"
)
_RANGE_MARK = re.compile(r"[~∼～〜\-–—]|부터")
# 날짜 하나짜리 구절에서 그 날짜가 마감이라는 표지. 있으면 "시작"이 있어도 마감으로 읽는다.
_END_WORD = re.compile(r"까지|마감")
# 날짜 하나 뒤에 오면 그 날짜가 시작이라는 표지. 사이에 시각("10:00", "9시 30분")이 올 수 있다.
_START_MARK = re.compile(
    r"\s*(?:\d{1,2}\s*(?::\s*\d{2}|시(?:\s*\d{1,2}\s*분)?)\s*)?(?:부터|이후|[~∼～〜])"
)
_YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class ApplicationPeriod:
    """신청 기간. 값을 모르면 None이다."""

    start: date | None = None
    end: date | None = None
    text: str | None = None

    @property
    def has_date(self) -> bool:
        return self.start is not None or self.end is not None


@dataclass(frozen=True)
class _Token:
    year: int | None
    month: int
    day: int
    weekday: int | None
    start: int
    end: int


def parse_published_date(value: str | None) -> date | None:
    """요청의 publishedDate("YYYY-MM-DD")를 읽는다. 다른 모양이면 None."""
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value.strip()):
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def parse_period(
    quote: str | None,
    *,
    published: date | None = None,
    title: str | None = None,
    body: str | None = None,
) -> ApplicationPeriod:
    """구절 하나를 신청 기간으로 읽는다. 날짜를 못 읽으면 원문만 담아 돌려준다."""
    if not isinstance(quote, str) or not quote.strip():
        return ApplicationPeriod()
    text = quote.strip()
    start, end = _read_dates(text, published, _hint_years(title, body))
    if start is not None and end is not None and start > end:
        # Backend와 같은 규칙: 시작이 마감보다 늦으면 둘 다 버린다.
        start = end = None
    return ApplicationPeriod(start=start, end=end, text=text)


def choose_period(
    quotes: Iterable[str | None],
    *,
    published: date | None = None,
    title: str | None = None,
    body: str | None = None,
) -> ApplicationPeriod:
    """후보 구절(본문 먼저, 그다음 첨부 순서) 가운데 날짜가 읽히는 첫 구절을 쓴다.

    날짜가 읽히는 후보가 없으면 첫 후보를 원문만으로 쓴다. 후보가 없으면 전부 None이다.
    """
    first: ApplicationPeriod | None = None
    for quote in quotes:
        period = parse_period(quote, published=published, title=title, body=body)
        if period.text is None:
            continue
        if period.has_date:
            return period
        first = first or period
    return first or ApplicationPeriod()


def date_spans(text: str) -> list[tuple[int, int]]:
    """글에서 날짜로 읽히는 부분의 위치(시작, 끝). 날짜 안의 숫자를 목록 번호와 구분할 때 쓴다."""
    return [(token.start, token.end) for token in _tokens(text)]


def _read_dates(
    text: str, published: date | None, hint_years: Sequence[int]
) -> tuple[date | None, date | None]:
    tokens = _tokens(text)
    if len(tokens) == 2:
        between = text[tokens[0].end : tokens[1].start]
        if len(between) > MAX_GAP_CHARS or not _RANGE_MARK.search(between):
            return None, None
        return _resolve(tokens[0], tokens[1], published, hint_years)
    if len(tokens) == 1:
        token = tokens[0]
        tail = text[token.end :]
        day_only = _DAY_ONLY_END.match(tail)
        if day_only:
            second = _day_only_token(token, day_only)
            if second is None:
                return None, None
            return _resolve(token, second, published, hint_years)
        only, _ = _resolve(token, None, published, hint_years)
        if _START_MARK.match(tail) or _is_start_only(text, tail):
            return only, None
        return None, only
    # 0개, 또는 3개 이상(1차·2차 모집, 다른 날짜가 섞인 구절)
    return None, None


def _is_start_only(text: str, tail: str) -> bool:
    """날짜 하나짜리 구절이 시작일을 말하는지: "접수 시작 9. 1.", "9. 1.(월) 오전 10시부터".

    "부터"는 날짜 뒤에 있을 때만 본다("공고일부터 9. 20."의 날짜는 마감이다).
    "까지"나 "마감"이 있으면 마감으로 읽는다.
    """
    if _END_WORD.search(text):
        return False
    return "시작" in text or "부터" in tail


def _tokens(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while (match := _DATE.search(text, position)) is not None:
        token = _to_token(match)
        if token is None:
            # 월·일이 될 수 없는 숫자(18.00, 3.50)다. 한 글자 뒤에서 다시 찾는다.
            position = match.start() + 1
            continue
        tokens.append(token)
        position = match.end()
    return tokens


def _to_token(match: re.Match[str]) -> _Token | None:
    groups = match.groupdict()
    year_text = groups["ky"] or groups["iy"] or groups["ny"]
    short_year = groups["kyy"] or groups["nyy"] or groups["nby"]
    month = int(groups["km"] or groups["im"] or groups["nm"])
    day = int(groups["kd"] or groups["id"] or groups["nd"])
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    year = int(year_text) if year_text else (2000 + int(short_year) if short_year else None)
    weekday = _WEEKDAYS.index(groups["weekday"]) if groups["weekday"] else None
    return _Token(year, month, day, weekday, match.start(), match.end())


def _day_only_token(first: _Token, match: re.Match[str]) -> _Token | None:
    day = int(match.group("day"))
    if not first.day <= day <= 31:
        # "28일 ~ 3일"은 다음 달일 수 있다. 달을 짐작하지 않는다.
        return None
    weekday = _WEEKDAYS.index(match.group("weekday")) if match.group("weekday") else None
    return _Token(None, first.month, day, weekday, first.end, first.end + match.end())


def _resolve(
    first: _Token, second: _Token | None, published: date | None, hint_years: Sequence[int]
) -> tuple[date | None, date | None]:
    """날짜 하나(second 없음) 또는 범위의 연도를 정한다."""
    if first.year is not None:
        return _with_start_year(first, second, first.year)
    if second is not None and second.year is not None:
        return _with_end_year(first, second, second.year)
    if published is not None:
        year = published.year + 1 if first.month < published.month else published.year
        return _with_start_year(first, second, year)

    # 게시일이 없다. 제목·본문의 연도는 요일로 확인될 때만 쓴다.
    tokens = [token for token in (first, second) if token is not None]
    if all(token.weekday is None for token in tokens):
        return None, None
    candidates = sorted({year for hint in hint_years for year in (hint, hint - 1)})
    matched = []
    for year in candidates:
        dates = _with_start_year(first, second, year)
        if _weekdays_agree(tokens, dates):
            matched.append(dates)
    return matched[0] if len(matched) == 1 else (None, None)


def _with_start_year(
    first: _Token, second: _Token | None, year: int
) -> tuple[date | None, date | None]:
    start = _make(year, first)
    if second is None:
        return start, None
    if second.year is not None:
        return start, _make(second.year, second)
    # 마감에 연도가 없다. 해를 넘기는지는 날짜를 만들기 전에 월·일 순서로 정한다.
    # 만든 날짜로 비교하면 "2027.12.20 ~ 2.29"의 마감이 2027년에 없는 날짜라 비교하지 못한다.
    end_year = year + 1 if _month_day(second) < _month_day(first) else year
    return start, _make(end_year, second)


def _with_end_year(first: _Token, second: _Token, year: int) -> tuple[date | None, date | None]:
    # 시작에 연도가 없다. 시작의 월·일이 마감보다 뒤면 전 해에 시작한 기간이다: 12.20 ~ 2027.1.5
    start_year = year - 1 if _month_day(first) > _month_day(second) else year
    return _make(start_year, first), _make(year, second)


def _month_day(token: _Token) -> tuple[int, int]:
    return token.month, token.day


def _weekdays_agree(tokens: Sequence[_Token], dates: tuple[date | None, date | None]) -> bool:
    for token, value in zip(tokens, dates, strict=False):
        if value is None:
            return False
        if token.weekday is not None and value.weekday() != token.weekday:
            return False
    return True


def _make(year: int, token: _Token) -> date | None:
    try:
        return date(year, token.month, token.day)
    except ValueError:  # 달력에 없는 날짜(2월 30일)
        return None


def _hint_years(title: str | None, body: str | None) -> tuple[int, ...]:
    """제목에 적힌 연도. 제목에 없으면 본문에 적힌 연도. 적힌 순서대로, 겹치는 것은 한 번만."""
    for text in (title, body):
        if not isinstance(text, str):
            continue
        years = tuple(dict.fromkeys(int(found) for found in _YEAR.findall(text)))
        if years:
            return years
    return ()
