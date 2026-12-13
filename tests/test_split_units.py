"""분류 단위 분리(split_units): 긴 단위만 줄바꿈·목록 기호에서 다시 자르고 이어 붙인다.

문장은 전부 테스트용으로 지은 것이다(실제 공고 문장을 넣지 않는다).
"""

import re

import pytest

from src.service.modules.document.preprocessing import DocumentPreprocessor

split_units = DocumentPreprocessor.split_units
split_sentences = DocumentPreprocessor.split_sentences


def squeeze(text: str) -> str:
    return re.sub(r"\s+", "", text)


def filler(count: int) -> str:
    """자를 곳이 없는(공백·기호 없는) count자짜리 글."""
    return "하" * count


LONG_LINES = "\n".join(
    [
        "지원 자격 안내",
        "- 직전 학기 성적이 일정 기준 이상인 학생",
        "- 소득 구간이 일정 구간 이하인 학생",
        "- 해당 지역에 주소를 둔 학생",
        "- 다른 장학금을 받고 있지 않은 학생",
        "- 봉사 활동 시간이 기준을 넘는 학생",
        "- 지도 교수의 추천을 받은 학생",
        "- 신청 서류를 기한 안에 낸 학생",
    ]
)


def test_short_units_are_the_same_as_split_sentences():
    text = "첫 문장이다. 둘째 문장이다.\n※ 셋째 줄이다"

    assert split_units(text) == split_sentences(text)
    assert split_units(text) == ["첫 문장이다.", "둘째 문장이다.", "※ 셋째 줄이다"]


def test_long_unit_is_cut_at_newlines_and_packed_up_to_the_limit():
    assert len(split_sentences(LONG_LINES)) == 1
    assert len(LONG_LINES) > 120

    units = split_units(LONG_LINES)

    assert len(units) > 1
    assert all(len(unit) <= 120 for unit in units)
    # 줄 하나씩이 아니라 여러 줄이 한 단위로 묶인다
    assert len(units) < len(LONG_LINES.splitlines())
    assert units[0].startswith("지원 자격 안내\n- 직전 학기")


def test_units_keep_every_character():
    text = LONG_LINES + "\n" + "○ 첫째 항목 " * 30

    assert squeeze("".join(split_units(text))) == squeeze(text)
    assert squeeze("".join(split_units(text))) == squeeze("".join(split_sentences(text)))


def test_line_is_never_cut_in_the_middle():
    lines = LONG_LINES.splitlines()

    for unit in split_units(LONG_LINES):
        for line in unit.splitlines():
            assert line in lines


@pytest.mark.parametrize("marker", ["○", "※", "①", "□", "￭", "▶"])
def test_inline_symbol_starts_a_new_piece_in_one_line_text(marker):
    # 본문은 줄바꿈 없이 온다
    items = [f"{marker} 항목 {index} " + filler(70) for index in range(4)]
    text = " ".join(items)
    assert "\n" not in text

    assert split_units(text) == items


def test_inline_numbers_and_korean_letters_start_a_new_piece():
    numbered = [f"{index}. " + filler(70) for index in range(1, 4)]
    lettered = [f"{letter}) " + filler(70) for letter in "가나다"]
    bracketed = [f"({index}) " + filler(70) for index in range(1, 4)]

    for items in (numbered, lettered, bracketed):
        assert split_units(" ".join(items)) == items


def test_date_is_not_cut_as_a_list_number():
    period = " 2026. 5. 6. 부터 2026. 5. 20. 까지이고 "
    text = "신청 기간은 " + filler(60) + period + filler(60) + " ○ 다음 항목 " + filler(20)

    units = split_units(text)

    assert len(units) == 2
    assert "2026. 5. 6. 부터 2026. 5. 20. 까지이고" in units[0]
    assert units[1].startswith("○ 다음 항목")


def test_broken_decimal_is_not_cut_as_a_list_number():
    text = filler(70) + " 평점 3. 5 이상 " + filler(70) + " ※ 참고 " + filler(10)

    units = split_units(text)

    assert "평점 3. 5 이상" in units[0]
    assert len(units) == 2


# 번호 앞 글이 이 정규식에 걸리면 날짜의 일부로 보고 자르지 않는다(바뀌면 안 되는 기준).
DATE_PART_REFERENCE = re.compile(r"\d\.\s*$")


@pytest.mark.parametrize(
    ("before", "is_date_part"),
    [
        ("기간 5. ", True),
        ("기간 5.   ", True),
        ("기간 5.\t", True),
        ("기간 5. ", True),  # 줄바꿈하지 않는 공백도 \s다
        ("기간 5.　", True),  # 전각 공백
        ("기간 ５. ", True),  # 전각 숫자는 \d에 든다
        ("5. ", True),  # 글의 맨 앞
        ("기간 ². ", False),  # 위첨자 2는 \d가 아니다
        ("기간 ⑤. ", False),  # 원 숫자는 \d가 아니다
        ("기간 5 . ", False),  # 숫자와 마침표 사이가 떨어져 있다
        ("기간 5.가 ", False),  # 마침표 뒤에 공백이 아닌 글자가 있다
        ("기간. ", False),
        (". ", False),
        (" ", False),
    ],
)
def test_number_after_a_date_part_is_judged_like_the_reference_regex(before, is_date_part):
    assert (DATE_PART_REFERENCE.search(before) is not None) is is_date_part

    text = before + "7. 다음 항목"
    cuts = DocumentPreprocessor._unit_cut_positions(text)

    assert (len(before) not in cuts) is is_date_part


def test_long_numbered_list_is_cut_at_every_number():
    # 번호가 많아도 번호마다 앞 글 전체를 다시 훑지 않는다(결과는 번호 수와 같다)
    items = [f"{index % 90 + 1}. 지어낸 항목" for index in range(3000)]
    text = " ".join(items)

    assert split_units(text, max_chars=8) == items


def test_hyphen_and_middle_dot_inside_a_line_are_not_cut_points():
    middle = " 2026-1학기 09:00 - 18:00 국어 · 영어 "
    text = filler(50) + middle + filler(50) + " ※ 끝 " + filler(10)

    units = split_units(text)

    assert "2026-1학기 09:00 - 18:00 국어 · 영어" in units[0]
    assert len(units) == 2


def test_long_unit_without_cut_points_stays_whole():
    text = filler(300)

    assert split_units(text) == [text]


def test_max_chars_can_be_changed():
    units = split_units(LONG_LINES, max_chars=40)

    assert all(len(unit) <= 40 for unit in units)
    assert len(units) > len(split_units(LONG_LINES))


def test_empty_text_gives_no_units():
    assert split_units("") == []
    assert split_units(" \n ") == []


def test_split_sentences_and_chunk_text_are_unchanged():
    # 서버 경로가 쓰는 기존 함수는 긴 단위를 자르지 않는다
    assert split_sentences(LONG_LINES) == [LONG_LINES]
    assert DocumentPreprocessor.chunk_text(LONG_LINES) == [LONG_LINES]
