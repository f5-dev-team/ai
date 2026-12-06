"""인용문 원문 대조: 출처에 글자 그대로 있는지, 위치(documentId, page)를 어떻게 정하는지."""

import re

import pytest

from src.service.modules.document_analysis.quotes import (
    QuoteMatch,
    SourceIndex,
    has_broken_decimal,
    quote_has_number,
)
from tests.source_fakes import body_source, hwp_source, pdf_source

NBSP = chr(0xA0)
IDEOGRAPHIC_SPACE = chr(0x3000)

BODY = "지원 자격: 직전 학기 평점 4.5 만점 기준 3.5 이상인 자. 3학년 이상 재학생."
PAGES = [
    "장학생 선발 공고\n1. 지원 자격\n직전 학기 평점 3.5 이상",
    "2. 제출 서류\n성적증명서 1부",
    "3. 기타\n경주시에 1년 이상 주민등록이",
    "되어 있는 자",
]


def test_body_quote_has_no_location():
    match = SourceIndex(body_source(BODY)).locate("3학년 이상 재학생")

    assert match == QuoteMatch("3학년 이상 재학생", None, None)


def test_pdf_quote_inside_one_page_gets_that_page_number():
    index = SourceIndex(pdf_source("3001", PAGES))

    assert index.locate("직전 학기 평점 3.5 이상") == QuoteMatch(
        "직전 학기 평점 3.5 이상", "3001", 1
    )
    assert index.locate("성적증명서 1부") == QuoteMatch("성적증명서 1부", "3001", 2)


def test_pdf_quote_spanning_pages_has_document_id_but_no_page():
    index = SourceIndex(pdf_source("3001", PAGES))

    match = index.locate("경주시에 1년 이상 주민등록이 되어 있는 자")

    assert match == QuoteMatch("경주시에 1년 이상 주민등록이 되어 있는 자", "3001", None)


def test_pdf_quote_on_several_pages_gets_the_first_page():
    index = SourceIndex(pdf_source("3001", ["재학생", "다른 내용", "재학생"]))

    assert index.locate("재학생") == QuoteMatch("재학생", "3001", 1)


def test_pdf_page_numbers_are_the_original_ones_when_empty_pages_were_dropped():
    # sources.py는 텍스트가 빈 페이지를 빼고 원래 번호를 남긴다.
    source = pdf_source("3001", ["첫 장", "둘째 장", "셋째 장"])
    without_second = type(source)(
        source.document_id, source.kind, (source.pages[0], source.pages[2])
    )

    assert SourceIndex(without_second).locate("셋째 장") == QuoteMatch("셋째 장", "3001", 3)


def test_hwp_quote_has_document_id_but_no_page():
    index = SourceIndex(hwp_source("3002", "지원 자격\n3학년 이상"))

    assert index.locate("3학년 이상") == QuoteMatch("3학년 이상", "3002", None)


@pytest.mark.parametrize(
    "quote",
    [
        pytest.param("1. 지원 자격 직전 학기 평점 3.5 이상", id="줄바꿈이 공백으로 온 인용문"),
        pytest.param("1. 지원 자격\n직전 학기 평점 3.5 이상", id="줄바꿈 그대로"),
        pytest.param("  직전 학기   평점 3.5 이상  ", id="연속 공백과 앞뒤 공백"),
        pytest.param(f"직전{NBSP}학기 평점 3.5 이상", id="NBSP"),
        pytest.param(f"직전{IDEOGRAPHIC_SPACE}학기 평점 3.5 이상", id="전각 공백"),
    ],
)
def test_whitespace_differences_still_match_and_quote_is_normalized(quote):
    match = SourceIndex(pdf_source("3001", PAGES)).locate(quote)

    assert match is not None
    assert match.page == 1
    assert "\n" not in match.quote
    assert "  " not in match.quote
    assert match.quote == match.quote.strip()


def test_source_text_with_odd_whitespace_matches_a_plain_quote():
    source = body_source(f"직전{NBSP}학기\t평점  3.5\n이상")

    assert SourceIndex(source).locate("직전 학기 평점 3.5 이상") == QuoteMatch(
        "직전 학기 평점 3.5 이상", None, None
    )


@pytest.mark.parametrize(
    "quote",
    [
        pytest.param("직전 학기 평점 3.0 이상", id="숫자가 다름"),
        pytest.param("직전학기 평점 3.5 이상", id="띄어쓰기를 고침"),
        pytest.param("평점 3.5 이상인 학생", id="말을 덧붙임"),
        pytest.param("직전 학기 평점 3.5 이상 성적증명서 1부", id="떨어진 두 구절을 이어 붙임"),
        pytest.param("", id="빈 문자열"),
        pytest.param(" \n ", id="공백뿐"),
    ],
)
def test_quote_that_is_not_in_the_source_is_not_found(quote):
    assert SourceIndex(pdf_source("3001", PAGES)).locate(quote) is None


def test_quote_from_another_source_is_not_found():
    assert SourceIndex(body_source(BODY)).locate("성적증명서 1부") is None


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        pytest.param("3. 5 이상", True, id="갈라진 소수"),
        pytest.param("직전 학기 평점 3. 5 이상", True, id="문장 안의 갈라진 소수"),
        pytest.param("4. 5 만점 기준 3.5 이상", True, id="만점이 갈라짐"),
        pytest.param("평점 3. 55 이상", True, id="소수 둘째 자리"),
        pytest.param("3. 5점", True, id="점이 붙은 갈라진 소수"),
        pytest.param("평점(3. 5)", True, id="닫는 괄호 앞"),
        pytest.param("평점 3. 5, 학년 2 이상", True, id="쉼표 앞"),
        pytest.param("직전 학기 평점 3. 5", True, id="문장 끝"),
        pytest.param("1. 3학년 이상, 직전 학기 평점 3.5 이상", False, id="번호 목록 뒤의 학년"),
        pytest.param("직전 학기 평점 3.5 이상(2026. 3. 1 기준)", False, id="끝 점 없는 날짜"),
        pytest.param("1. 3.5 이상", False, id="번호 목록 뒤의 소수"),
        pytest.param("1. 3.5 이상(4.5 만점)", False, id="번호 목록 뒤의 정상 소수"),
        pytest.param("2. 직전 학기 평점 3.5 이상", False, id="번호 목록 뒤의 글자"),
        pytest.param("3.5 이상", False, id="정상 소수"),
        pytest.param("4.5 만점 기준 3.5 이상", False, id="정상 소수 둘"),
        pytest.param("2026. 3. 1. 기준", False, id="날짜"),
        pytest.param("만 29세 이하(2026. 3. 1. 기준)", False, id="나이 기준일"),
        pytest.param("3학년 이상", False, id="점 없음"),
        pytest.param("", False, id="빈 문자열"),
    ],
)
def test_has_broken_decimal(quote, expected):
    assert has_broken_decimal(quote) is expected


@pytest.mark.parametrize(
    ("quote", "value", "expected"),
    [
        pytest.param("직전 학기 평점 4.5 만점 기준 3.5 이상", 4.5, True, id="4.5 만점"),
        pytest.param("직전 학기 평점 4.50 만점 기준 3.5 이상", 4.5, True, id="4.50 = 4.5"),
        pytest.param("평점 3.5 이상(4.5만점)", 4.5, True, id="붙여 쓴 만점"),
        pytest.param("4.3 만점 기준 3.3 이상", 4.3, True, id="4.3"),
        pytest.param("100점 만점에 80점 이상", 100.0, True, id="정수와 100.0"),
        pytest.param("4 만점", 4.0, True, id="4와 4.0"),
        pytest.param("직전학기 성적 평점 3.0점 이상인 자", 4.5, False, id="구절에 없는 만점"),
        pytest.param("14.5점 이상", 4.5, False, id="14.5 안의 4.5"),
        pytest.param("4.55 만점", 4.5, False, id="4.55 안의 4.5"),
        pytest.param("4. 5 만점", 4.5, False, id="갈라진 숫자"),
        pytest.param("평점 우수자", 4.5, False, id="숫자 없음"),
        pytest.param("", 4.5, False, id="빈 문자열"),
    ],
)
def test_quote_has_number(quote, value, expected):
    assert quote_has_number(quote, value) is expected


def test_enclosing_match_returns_the_longer_span_that_contains_the_quote():
    index = SourceIndex(body_source("지원 대상: 기초생활수급자 및\n차상위계층 가정"))
    pattern = re.compile(r"기초생활수급자 및 차상위계층")

    assert index.enclosing_match("차상위계층", pattern) == "기초생활수급자 및 차상위계층"
    # 돌려준 구간은 원문에 있으므로 인용문으로 다시 찾을 수 있다.
    assert index.locate("기초생활수급자 및 차상위계층") is not None


def test_enclosing_match_is_none_when_nothing_longer_contains_the_quote():
    index = SourceIndex(body_source("차상위계층 우대"))

    assert index.enclosing_match("차상위계층", re.compile(r"차상위계층")) is None
    assert index.enclosing_match("기초생활수급자", re.compile(r"차상위계층 우대")) is None
    assert index.enclosing_match("  ", re.compile(r"차상위계층")) is None
