"""입력 고르기: 출처 전체를 LLM 호출 단위로 나눈다."""

import re

import pytest

from src.service.modules.document_analysis.selection import (
    MAX_CHARS_PER_CALL,
    ExtractionUnit,
    select_all_sources,
)
from tests.source_fakes import body_source, hwp_source, make_input, pdf_source


def squeeze(text: str) -> str:
    """공백을 모두 없앤 글자열. 나눈 조각을 합치면 원문과 같은지 볼 때 쓴다."""
    return re.sub(r"\s+", "", text)


def test_one_unit_per_source_in_request_order():
    body = body_source("본문 내용")
    pdf = pdf_source("3001", ["첫 장", "둘째 장"])
    hwp = hwp_source("3002", "한글 문서")

    units = select_all_sources(make_input(body, pdf, hwp))

    assert units == [
        ExtractionUnit(body, 1, 1, "본문 내용"),
        ExtractionUnit(pdf, 1, 1, "첫 장\n\n둘째 장"),
        ExtractionUnit(hwp, 1, 1, "한글 문서"),
    ]


def test_no_sources_gives_no_units():
    assert select_all_sources(make_input()) == []


def test_unit_text_has_no_page_markers():
    pdf = pdf_source("3001", ["첫 장", "둘째 장", "셋째 장"])

    (unit,) = select_all_sources(make_input(pdf))

    assert unit.text == "첫 장\n\n둘째 장\n\n셋째 장"


def test_default_limit_keeps_a_typical_notice_in_one_call():
    pages = ["가" * 800 for _ in range(11)]  # 실제 공고 PDF와 비슷한 크기(약 9,000자)

    units = select_all_sources(make_input(pdf_source("3001", pages)))

    assert len(units) == 1
    assert len(units[0].text) < MAX_CHARS_PER_CALL


def test_long_pdf_is_split_at_page_boundaries():
    pages = ["가" * 40, "나" * 40, "다" * 40, "라" * 40, "마" * 40]
    pdf = pdf_source("3001", pages)

    units = select_all_sources(make_input(pdf), max_chars=100)

    assert [unit.text for unit in units] == [
        f"{pages[0]}\n\n{pages[1]}",
        f"{pages[2]}\n\n{pages[3]}",
        pages[4],
    ]
    assert [(unit.part, unit.total) for unit in units] == [(1, 3), (2, 3), (3, 3)]
    assert all(unit.source is pdf for unit in units)


def test_long_single_text_is_split_at_whitespace():
    words = [f"단어{number:03d}" for number in range(60)]  # 한 줄짜리 본문(Backend sourceText)
    body = body_source(" ".join(words))

    units = select_all_sources(make_input(body), max_chars=50)

    assert len(units) > 1
    assert all(len(unit.text) <= 50 for unit in units)
    # 단어 중간에서 자르지 않는다.
    assert [word for unit in units for word in unit.text.split()] == words
    assert [unit.part for unit in units] == list(range(1, len(units) + 1))
    assert {unit.total for unit in units} == {len(units)}


def test_text_without_whitespace_is_cut_by_length():
    text = "가" * 130
    body = body_source(text)

    units = select_all_sources(make_input(body), max_chars=50)

    assert [len(unit.text) for unit in units] == [50, 50, 30]
    assert "".join(unit.text for unit in units) == text


def test_splitting_keeps_every_character_in_order():
    pages = [
        "지원 자격 " * 30,
        "가" * 75,
        "제출 서류\n성적증명서 1부\n" * 12,
        "짧은 장",
    ]
    pdf = pdf_source("3001", pages)

    units = select_all_sources(make_input(pdf), max_chars=64)

    assert all(len(unit.text) <= 64 for unit in units)
    assert squeeze("".join(unit.text for unit in units)) == squeeze("".join(pages))


def test_sources_are_split_independently():
    body = body_source("짧은 본문")
    pdf = pdf_source("3001", ["가" * 40, "나" * 40, "다" * 40])

    units = select_all_sources(make_input(body, pdf), max_chars=50)

    assert [(unit.source.document_id, unit.part, unit.total) for unit in units] == [
        (None, 1, 1),
        ("3001", 1, 3),
        ("3001", 2, 3),
        ("3001", 3, 3),
    ]


@pytest.mark.parametrize("max_chars", [0, -1])
def test_non_positive_max_chars_is_rejected(max_chars):
    # 0 이하이면 자르기가 텍스트를 줄이지 못해 끝나지 않는다(PR #13 리뷰).
    with pytest.raises(ValueError):
        select_all_sources(make_input(body_source("본문 내용")), max_chars=max_chars)
