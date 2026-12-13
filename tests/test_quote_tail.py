"""인용문이 원문에서 놓인 자리 바로 뒤의 글(quote_tail.QuoteTails).

후처리가 국적 값 조건의 잘려 나간 단서를 보는 데 쓴다. 뒤 글이 너무 길면 다음 문장을 앞 조건의
단서로 읽고, 너무 짧으면 단서를 놓친다.
"""

import pytest

from src.service.modules.document_analysis.quote_tail import (
    BRACKET_TAIL_LENGTH,
    TAIL_LENGTH,
    QuoteTails,
)
from tests.source_fakes import body_source, pdf_source

QUOTE = "대한민국 국적 보유자"


def tails(text: str, quote: str = QUOTE) -> tuple[str, ...]:
    return QuoteTails(body_source(text)).find(quote)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "지원자격 - 대한민국 국적 보유자(복수국적자 지원 가능) - 학부 2, 3학년",
            "(복수국적자 지원 가능)",
            id="바로 뒤 괄호. 다음 항목에서 끊는다",
        ),
        pytest.param(
            "○ 대한민국 국적 보유자 ※복수국적자 지원 가능\n○ 학부 2, 3학년",
            " ※복수국적자 지원 가능",
            id="같은 줄의 ※ 단서. 줄 끝에서 끊는다",
        ),
        pytest.param(
            "○ 대한민국 국적 보유자\n※ 복수국적자 지원 가능\n○ 학부 2, 3학년",
            "※ 복수국적자 지원 가능",
            id="다음 줄이 단서로 시작",
        ),
        pytest.param(
            "○ 대한민국 국적 보유자\n○ 학부 2, 3학년(복수전공자 포함)",
            "",
            id="다음 줄이 단서가 아니면 보지 않는다",
        ),
        pytest.param(
            "대한민국 국적 보유자. 재외국민 특별전형 입학자는 별도 공고를 따른다.",
            "",
            id="문장이 끝나면 다음 문장은 보지 않는다",
        ),
        pytest.param(
            "대한민국 국적 보유자. 단, 복수국적자도 지원할 수 있다.",
            ". 단, 복수국적자도 지원할 수 있다.",
            id="문장이 끝나도 단으로 이어지면 본다",
        ),
        pytest.param(
            "대한민국 국적 보유자 (복수국적자\n지원 가능) 2. 선발 인원",
            " (복수국적자\n지원 가능)",
            id="괄호가 줄을 넘어간다",
        ),
        pytest.param(
            "대한민국 국적 보유자 ① 3학년 이상 ② 영주권자 제외",
            "",
            id="동그라미 번호 항목에서 끊는다",
        ),
        pytest.param("대한민국 국적 보유자", "", id="글의 끝"),
    ],
)
def test_tail_is_the_note_right_after_the_quote(text, expected):
    assert tails(text) == (expected,)


def test_tail_is_given_for_every_place_the_quote_appears():
    text = "1) 대한민국 국적 보유자(복수국적자 지원 가능)\n2) 대한민국 국적 보유자로서 3학년"

    assert tails(text) == ("(복수국적자 지원 가능)", "로서 3학년")


def test_tail_follows_the_quote_across_whitespace_differences():
    # 인용문은 공백이 정리돼 있고 원문은 줄바꿈이 남아 있다(PDF).
    source = pdf_source("3001", ["지원 대상: 대한민국\n국적  보유자(복수국적자 지원 가능)"])

    assert QuoteTails(source).find(QUOTE) == ("(복수국적자 지원 가능)",)


def test_tail_right_after_the_quote_keeps_the_leading_word():
    # "외국인" 뒤가 "유학생"으로 이어지는지 볼 때 쓴다.
    assert tails("신청 대상: 외국인 유학생 중 3학년 이상", "외국인") == (" 유학생 중 3학년 이상",)


def test_tail_is_cut_by_length():
    long_line = "가" * 200
    bracket = "(" + "나" * 300 + ")"

    assert tails(f"{QUOTE}{long_line}") == ("가" * TAIL_LENGTH,)
    # 닫는 괄호가 너무 멀면 괄호로 보지 않고 길이로 끊는다.
    assert len(tails(f"{QUOTE}{bracket}")[0]) == TAIL_LENGTH
    assert BRACKET_TAIL_LENGTH > TAIL_LENGTH


@pytest.mark.parametrize("quote", ["", "   ", "원문에 없는 구절"])
def test_no_tail_when_the_quote_is_empty_or_missing(quote):
    assert tails("대한민국 국적 보유자(복수국적자 지원 가능)", quote) == ()
