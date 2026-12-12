"""신청 기간 구절의 항목 이름 확인: 구절이 있는 줄이나 목록의 제목에 낱말이 있는지.

원문은 12/9 기준 공고 60건에 나온 모양을 줄여서 다시 쓴 것이다.
"""

from datetime import date

import pytest

from src.service.modules.document_analysis.period import parse_period
from src.service.modules.document_analysis.period_label import LABEL_WORDS, has_application_label
from tests.source_fakes import body_source, hwp_source, pdf_source


def test_label_words_are_exactly_these_five():
    assert LABEL_WORDS.pattern.split("|") == ["신청", "접수", "모집", "지원", "추천"]


# ---------- 구절이 있는 줄 ----------


@pytest.mark.parametrize(
    "label",
    ["3. 신청기간:", "5. 접수기간 :", "2. 모집기간 :", "나. 지원마감 :", "마. 추천기한 :"],
)
def test_quote_passes_when_its_own_item_name_has_a_word(label):
    quote = "2026. 11. 27.(금), 10:30 ~ 12. 6.(일), 23:59"
    source = body_source(f"1. 대상: 재학생 {label} {quote} 6. 제출서류: 성적증명서")

    assert has_application_label(source, quote) is True


def test_word_after_the_quote_in_the_same_item_counts():
    source = body_source("1. 대상: 재학생 2. 2026. 12. 4.(금)까지 신청서 제출 3. 문의: 장학팀")

    assert has_application_label(source, "2026. 12. 4.(금)까지") is True


def test_word_inside_the_quote_counts():
    # 모델이 항목 이름까지 구절에 넣었다.
    source = hwp_source(
        "3002", "4. 선발인원 : 2명\n5. 기타사항 : 장학금신청 기한 1월중(예정), 지급 1월말"
    )

    assert has_application_label(source, "장학금신청 기한 1월중(예정)") is True


def test_text_without_any_marker_is_one_item():
    source = body_source("지원 자격은 3학년 이상이며 2026. 12. 4.(금)까지 내야 한다.")

    assert has_application_label(source, "2026. 12. 4.(금)까지") is True


# ---------- 신청 기간이 아닌 기간: 줄에도 제목에도 낱말이 없다 ----------

CONFIRMATION = (
    "근로지 배정 결과는 개별 안내합니다. "
    "□ 2026-2학기 근로장학생 '참여 확인서' 제출 (필수) "
    "1. 제출방법: 온라인 양식 작성 "
    "2. 제출기한: 2026. 9. 4.(금), 12:00까지 "
    "* 기한 내 제출하지 않으면 근로 의사가 없는 것으로 봅니다."
)
SURVEY = (
    "방학 중 계속 근로를 희망하는지 조사합니다. "
    "□ 2026-2학기 근로장학생 방학 중 '계속근로' 여부 조사 "
    "1. 조사방법: 온라인 양식 작성 (마감 전까지 수정 가능) "
    "2. 입력기간: 2026. 11. 18.(수), 09:30 ~ 11. 24.(화), 17:30 "
    "3. 유의사항: 다른 근로지와 겹치지 않아야 함"
)


def test_submission_deadline_of_a_confirmation_form_does_not_pass():
    assert has_application_label(body_source(CONFIRMATION), "2026. 9. 4.(금), 12:00까지") is False


def test_input_period_of_a_survey_does_not_pass():
    quote = "2026. 11. 18.(수), 09:30 ~ 11. 24.(화), 17:30"

    assert has_application_label(body_source(SURVEY), quote) is False


def test_word_in_a_neighbouring_item_does_not_count():
    # 앞뒤 항목에 낱말이 있어도 구절의 항목과 그 목록의 제목만 본다.
    source = body_source(
        "□ 근로장학생 확인서 제출 1. 대상: 근로장학금 신청 학생 "
        "2. 제출기한: 2026. 9. 4.(금)까지 3. 접수처: 장학팀"
    )

    assert has_application_label(source, "2026. 9. 4.(금)까지") is False


# ---------- 목록의 제목 ----------


def test_numbered_item_passes_by_the_title_before_item_one():
    source = body_source(
        "□ 2027년 1학기 장학금 신청 안내 1. 대상: 재학생 2. 기간: 2026. 11. 24.(화) ~ 12. 8.(화)"
    )

    assert has_application_label(source, "2026. 11. 24.(화) ~ 12. 8.(화)") is True


def test_bullet_under_a_numbered_item_passes_by_that_item():
    # 구절 앞에는 붙임표뿐이다. 붙임표 목록의 제목인 "1) 1차 온라인 접수"로 통과한다.
    source = body_source(
        "3. 선발 일정 1) 1차 온라인 접수 - 2026. 8. 24.(월) ~ 9. 8.(화) "
        "2) 2차 우편 접수 - 2026. 9. 14.(월) ~ 9. 18.(금)"
    )

    assert has_application_label(source, "2026. 8. 24.(월) ~ 9. 8.(화)") is True


def test_only_the_nearest_title_is_checked():
    # "나."의 목록 제목은 "1. 확인서 제출"이다. 그 위의 "□ … 신청 안내"까지 올라가지 않는다.
    source = body_source(
        "□ 장학금 신청 안내 1. 확인서 제출 가. 제출방법: 온라인 나. 제출기한: 2026. 9. 4.(금)까지"
    )

    assert has_application_label(source, "2026. 9. 4.(금)까지") is False


def test_date_on_the_line_after_its_item_name_passes_by_that_line():
    page = "6. 제출처\n담당자 연락처\n7. 신청기간\n2026. 9. 7. (월) ~ 2026. 10. 31. (토)\n(55일)"
    source = pdf_source("3001", [page])

    assert has_application_label(source, "2026. 9. 7. (월) ~ 2026. 10. 31. (토)") is True


def test_table_cell_far_from_its_header_does_not_pass():
    # 알려진 한계: 표에서 "신청기간" 칸과 날짜 칸이 다른 줄이고 제목으로도 이어지지 않는다.
    source = hwp_source(
        "3002",
        "구분\n신청기간\n선발 인원\n※ 인원은 바뀔 수 있음\n9월 1일 ∼ 10월 30일\n20명",
    )

    assert has_application_label(source, "9월 1일 ∼ 10월 30일") is False


# ---------- 항목 나누기 ----------


def test_numbers_inside_a_date_are_not_item_numbers():
    # "9."와 "4."를 번호로 보면 구절이 "5. 신청기한:"에서 떨어져 나간다.
    source = body_source("5. 신청기한: 9. 4.(금)까지")

    assert has_application_label(source, "9. 4.(금)까지") is True


def test_two_digit_year_before_a_date_is_not_an_item_number():
    # "26."을 26번 항목으로 보면 구절이 "1. … (신청기간 :"에서 떨어져 나간다.
    source = body_source(
        "장학생 선발을 아래와 같이 안내합니다. "
        "1. 선발분야 : 생활비 장학금(신청기간 : 26. 3. 2.(월) ~ 3. 20.(금) 17:00) "
        "2. 선발인원 : 100명 3. 지급금액 : 1인 100만원"
    )

    assert has_application_label(source, "26. 3. 2.(월) ~ 3. 20.(금) 17:00") is True


@pytest.mark.parametrize(
    ("number", "expected"),
    [(20, True), (26, True), (39, True), (13, False), (19, False), (40, False)],
)
def test_only_twenty_to_thirty_nine_is_read_as_a_year(number, expected):
    # 범위 밖의 숫자는 목록 번호로 남아 구절이 "1. 신청기간"에서 떨어진다.
    source = body_source(
        f"아래와 같이 안내합니다. 1. 신청기간 : {number}. 9. 1.(화) ~ 9. 5.(토) 2. 선발인원 : 10명"
    )

    assert has_application_label(source, f"{number}. 9. 1.(화) ~ 9. 5.(토)") is expected


def test_two_digit_year_does_not_borrow_a_word_from_the_next_item():
    source = body_source("1. 제출마감: 26. 12. 15.(화) 2. 신청방법: 온라인 양식 작성")

    assert has_application_label(source, "26. 12. 15.(화)") is False


def test_answer_deadline_of_a_survey_without_a_year_does_not_pass():
    source = body_source(
        "계속 근로 여부를 조사하니 아래 안내를 읽고 답변 바랍니다. "
        "1. 본 답변 제출마감: ~12.15.(화) 오전 09:00 (이후 변경 불가) * 마감 전까지 수정 가능 "
        "2. 조사 방법: 온라인 양식 제출"
    )

    assert has_application_label(source, "~12.15.(화) 오전 09:00") is False


def test_two_digit_year_passes_the_label_check_and_is_read_as_the_year():
    # 항목 이름 확인만 두 자리 연도를 알아보면, 통과한 구절의 연도를 날짜 파서가 버린다.
    source = body_source("1. 신청기간: 26. 3. 2.(월) ~ 3. 20.(금) 2. 제출서류: 신청서")
    quote = "26. 3. 2.(월) ~ 3. 20.(금)"

    assert has_application_label(source, quote) is True
    period = parse_period(quote, published=date(2026, 4, 1))
    assert (period.start, period.end) == (date(2026, 3, 2), date(2026, 3, 20))


def test_item_number_thirteen_before_a_date_stays_an_item_number():
    # 13은 연도로 보지 않는다. "13."을 지우면 구절이 12번 항목의 "신청"을 빌려 통과한다.
    source = body_source("12. 신청 방법: 온라인 양식 작성 13. 9. 1.(화)까지 확인서 제출")

    assert has_application_label(source, "9. 1.(화)까지") is False


def test_item_number_before_a_date_with_a_four_digit_year_stays_an_item_number():
    # 두 자리 연도 뒤에 네 자리 연도가 또 올 수는 없다. "21."은 21번 항목이다.
    source = body_source("20. 신청 방법: 온라인 양식 작성 21. 2026. 12. 1.(화)까지 확인서 제출")

    assert has_application_label(source, "2026. 12. 1.(화)까지") is False


def test_two_digit_item_number_without_a_date_stays_an_item_number():
    source = body_source("20. 신청 방법: 온라인 양식 작성 21. 확인서 제출기한: 9. 4.(금)까지")

    assert has_application_label(source, "9. 4.(금)까지") is False


def test_private_use_bullet_of_hwp_starts_an_item():
    bullet = "\U000f02b2"
    source = hwp_source(
        "3002", f"유의사항 {bullet} 신청서 양식 안내 {bullet} 서류 보완 기한 2026. 11. 3.(화)까지"
    )

    assert has_application_label(source, "2026. 11. 3.(화)까지") is False


def test_line_break_before_a_marker_is_not_an_item_of_its_own():
    # 줄바꿈을 따로 항목으로 세면 "-" 목록의 제목이 빈 항목이 되어 "□ … 신청 안내"를 찾지 못한다.
    source = hwp_source(
        "3002", "□ 장학금 신청 안내\n  - 기간: 2026. 11. 3.(화)까지\n  - 문의: 장학팀"
    )

    assert has_application_label(source, "2026. 11. 3.(화)까지") is True


def test_quote_broken_across_lines_is_found():
    source = hwp_source("3002", "신청기간:\n2026. 11. 24.(화)   09:00 ~\n12. 8.(화) 18:00")

    assert has_application_label(source, "2026. 11. 24.(화) 09:00 ~ 12. 8.(화) 18:00") is True


def test_quote_across_a_page_break_is_found():
    pages = ["7. 신청기간\n2026. 9. 7. (월) ~", "2026. 10. 31. (토)\n8. 진행일정"]
    source = pdf_source("3001", pages)

    assert has_application_label(source, "2026. 9. 7. (월) ~ 2026. 10. 31. (토)") is True


# ---------- 구절이 여러 곳에 있거나 없을 때 ----------


def test_one_labeled_place_is_enough_when_the_quote_appears_twice():
    source = body_source("□ 설명회 일정 - 2026. 9. 1.(화) □ 신청기간 - 2026. 9. 1.(화)")

    assert has_application_label(source, "2026. 9. 1.(화)") is True


@pytest.mark.parametrize("quote", ["2026. 9. 5.(토)까지", "", "  \n "])
def test_quote_that_is_not_in_the_source_does_not_pass(quote):
    assert has_application_label(body_source("3. 신청기간: 2026. 9. 4.(금)까지"), quote) is False
