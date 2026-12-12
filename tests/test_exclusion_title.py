"""제외 제목 찾기: 인용문이 "선발제외대상" 같은 제목 아래의 항목인지. LLM·네트워크 없음.

본문은 줄바꿈 없이 한 줄로 오고, 첨부(HWP·PDF)는 줄바꿈이 남아 있다.
"""

import pytest

from src.service.modules.document_analysis.exclusion_title import (
    ExclusionTitles,
    exclusion_title_text,
)
from tests.source_fakes import body_source, hwp_source, pdf_source


def find(source, quote: str) -> str | None:
    return ExclusionTitles(source).find(quote)


# ---------- 제목 한 줄이 제외 제목인가 ----------


@pytest.mark.parametrize(
    ("raw", "title"),
    [
        ("□ 선발제외대상", "선발제외대상"),
        ("2. 제외대상", "제외대상"),
        ("라. 지급 제외자", "지급 제외자"),
        ("6. 선발제외:", "선발제외"),
        ("선발 제외 대상", "선발 제외 대상"),
        ("추천 제외대상자", "추천 제외대상자"),
        ("5. 지원 결격사유", "지원 결격사유"),
        ("장학생 결격 사유", "장학생 결격 사유"),
        ("지원불가", "지원불가"),
        ("4. 근로 불가", "근로 불가"),
        ("□ 신청 불가 대상", "신청 불가 대상"),
        ("○ 지원 제한 대상", "지원 제한 대상"),
        ("자격 제한", "자격 제한"),
        # 괄호 안 글과 앞뒤 기호는 뗀다.
        ("❒ 지원제외(등록금성 장학금)", "지원제외"),
        ("- 지원 결격 사유(장학금 환수 대상)", "지원 결격 사유"),
        # HWP 변환에서 낱말 사이에 끼는 제어 문자
        ("\x01 \x01 장학생\x01 결격\x01 사유", "장학생 결격 사유"),
    ],
)
def test_exclusion_title_is_recognized(raw, title):
    assert exclusion_title_text(raw) == title


@pytest.mark.parametrize(
    "raw",
    [
        # 낱말이 괄호 안에만 있다. 제목은 자격·서류를 말한다.
        "1. 추천자격(기수혜자 제외)",
        "4. 제출서류(서류 미비, 미제출시 심사제외)",
        "2. 지원자격(제외대상 첨부참조)",
        "다. 성적기준(계절학기 합산 불가)",
        # 낱말로 끝나지만 제목이 아니라 문장이다.
        "장학금수혜기간중 휴학불가",
        "휴학생 지원 불가",
        "※ 부정근로적발시최대2년간참여제한",
        "- 필수 참석, 화상면접 전환 불가",
        "70점 미만자, 부정근로 및 근로불성실자 선발 제외",
        # 낱말 뒤에 다른 말이 이어진다.
        "※전공 제한 없음",
        "5. 지원 제외 및 환수 사항",
        "장학생 자격제한 및 상실",
        "추천 제한사항 부존재 확인서",
        # "불가", "제한"은 앞에 명사가 있어야 한다.
        "□ 불가",
        "제한 사항",
        # 괄호가 끊긴 조각
        "불가)",
        "지급 불가)",
        # 제목 전체가 괄호 안이면 읽지 못한다(알려진 한계. 놓치면 지금과 같다).
        "[ 제외대상 ]",
        # 넣지 않은 낱말
        "9. 유의사항",
        "□ 장학금 환수",
        "5. 중복지원 방지",
        "□ 지원자격",
        "",
    ],
)
def test_other_title_is_not_an_exclusion_title(raw):
    assert exclusion_title_text(raw) is None


# ---------- 인용문이 제외 제목 아래에 있는가 ----------

NOTICE = (
    "□ 지원자격 1) 3학년 이상 재학생 2) 직전학기 평점 3.0 이상 "
    "□ 선발제외대상 1) 2026-2학기 현재 휴학생, 초과학기생 2) 타 장학금 수혜자 "
    "□ 제출서류 1) 신청서 2) 재학증명서"
)


@pytest.mark.parametrize("quote", ["2026-2학기 현재 휴학생, 초과학기생", "타 장학금 수혜자"])
def test_numbered_item_under_an_exclusion_title_gets_that_title(quote):
    assert find(body_source(NOTICE), quote) == "선발제외대상"


@pytest.mark.parametrize("quote", ["3학년 이상 재학생", "직전학기 평점 3.0 이상", "재학증명서"])
def test_item_under_another_title_gets_nothing(quote):
    assert find(body_source(NOTICE), quote) is None


def test_part_of_an_item_gets_the_title_of_that_item():
    assert find(body_source(NOTICE), "초과학기생") == "선발제외대상"


def test_bullet_items_under_a_title_line_in_an_attachment():
    source = hwp_source(
        "3001",
        "❒ 지원제외(등록금성 장학금)\n- 서울 포항학사 입사생\n- 학점은행제, 직업학교 재학생\n"
        "❒ 제출서류\n- 신청서",
    )

    assert find(source, "서울 포항학사 입사생") == "지원제외"
    assert find(source, "학점은행제, 직업학교 재학생") == "지원제외"
    assert find(source, "신청서") is None


def test_title_with_control_characters_between_its_words():
    source = hwp_source(
        "3001", "\x01 \x01 장학생\x01 결격\x01 사유\n○ 휴학, 질병 등으로 학업을 중단한 학생"
    )

    assert find(source, "휴학, 질병 등으로 학업을 중단한 학생") == "장학생 결격 사유"


def test_title_on_another_pdf_page_still_counts():
    source = pdf_source("3001", ["2. 제외대상", "가. 휴학생\n나. 타 장학금 수혜자"])

    assert find(source, "타 장학금 수혜자") == "제외대상"


@pytest.mark.parametrize(
    "text",
    [
        "6. 선발제외: 휴학생, 초과 학기자, 근로 불성실자",
        "선발제외 : 휴학생, 초과 학기자, 근로 불성실자",
    ],
)
def test_title_before_a_colon_on_the_same_line(text):
    assert find(body_source(text), "휴학생, 초과 학기자, 근로 불성실자") == "선발제외"


def test_same_line_title_counts_only_right_before_the_quote():
    # 인용문 앞에 다른 글이 끼면 그 줄의 어디까지가 제외 대상인지 알 수 없다.
    source = body_source("6. 선발제외: 휴학생. 단, 군 복무 휴학은 가능하며 3학년 이상 재학생")

    assert find(source, "3학년 이상 재학생") is None


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        ("1. 추천자격(기수혜자 제외) 가. 3학년 이상 나. 평점 3.0 이상", "3학년 이상"),
        ("4. 제출서류(서류 미비, 미제출시 심사제외) 가. 재학증명서", "재학증명서"),
        ("□ 장학금수혜기간중 휴학불가 - 평점평균 90점 이상", "평점평균 90점 이상"),
        ("※전공 제한 없음 - 4년제 대학 재학생", "4년제 대학 재학생"),
        ("□ 불가 - 휴학생", "휴학생"),
    ],
)
def test_title_that_only_contains_a_word_does_not_count(text, quote):
    assert find(body_source(text), quote) is None


def test_broken_line_ending_with_a_word_is_not_a_title():
    source = hwp_source(
        "3001", "□ 지원자격 (타 장학금과 중복수혜\n불가)\n- 직전학기 12학점 이상 이수자"
    )

    assert find(source, "직전학기 12학점 이상 이수자") is None


def test_line_without_a_marker_under_a_title_does_not_count():
    # 기호 없는 줄은 어느 제목에 속하는지 알기 어렵다.
    source = hwp_source("3001", "□ 선발제외대상\n휴학생\n문의: 장학팀")

    assert find(source, "휴학생") is None


def test_quote_found_in_two_places_needs_both_under_an_exclusion_title():
    mixed = body_source("□ 지원자격 - 차상위계층 □ 지원불가 - 차상위계층")
    both = body_source("□ 지원불가 - 차상위계층 □ 선발제외 - 차상위계층")

    assert find(mixed, "차상위계층") is None
    assert find(both, "차상위계층") == "지원불가"


def test_spaces_and_line_breaks_inside_the_quote_are_ignored():
    source = hwp_source("3001", "□ 선발제외대상\n- 2026-2학기 현재 휴학생,\n  초과학기생")

    assert find(source, "2026-2학기 현재 휴학생, 초과학기생") == "선발제외대상"


@pytest.mark.parametrize("quote", ["졸업예정자", "", "   "])
def test_quote_that_is_not_in_the_source_gets_nothing(quote):
    assert find(body_source(NOTICE), quote) is None


def test_text_without_any_marker_gets_nothing():
    assert find(body_source("휴학생과 초과학기생은 선발하지 않습니다"), "휴학생") is None


def test_one_instance_answers_many_quotes():
    titles = ExclusionTitles(body_source(NOTICE))

    assert [titles.find(quote) for quote in ("타 장학금 수혜자", "신청서", "타 장학금 수혜자")] == [
        "선발제외대상",
        None,
        "선발제외대상",
    ]
