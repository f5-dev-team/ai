"""신청 기간 날짜 파서: 구절 → 시작일·마감일.

구절은 12/9 기준 공고 60건에 실제로 나온 표기를 옮기거나 줄인 것이다.
"""

from datetime import date

import pytest

from src.service.modules.document_analysis import period_label
from src.service.modules.document_analysis.contract_validator import validate_application_period
from src.service.modules.document_analysis.period import (
    SHORT_YEARS,
    ApplicationPeriod,
    choose_period,
    parse_period,
    parse_published_date,
)


def dates(quote: str, **context) -> tuple[date | None, date | None]:
    period = parse_period(quote, **context)
    return period.start, period.end


# ---------- 연도가 적힌 구절 ----------


@pytest.mark.parametrize(
    ("quote", "start", "end"),
    [
        ("2026. 5. 6.(수) 10시 ~ 5. 22.(금) 17시", date(2026, 5, 6), date(2026, 5, 22)),
        ("2026.07.30(목) - 08.12(수)", date(2026, 7, 30), date(2026, 8, 12)),
        (
            "2026년 12월 14일(월) ~ 2027년 1월 4일(월)",
            date(2026, 12, 14),
            date(2027, 1, 4),
        ),
        ("’26.10.26.(월) ~ ’26.11.10.(화)", date(2026, 10, 26), date(2026, 11, 10)),
        ("'26년 3월 2일부터 '26년 3월 13일까지", date(2026, 3, 2), date(2026, 3, 13)),
        ("2026 년 10 월 19 일 ~ 2026 년 10 월 30 일", date(2026, 10, 19), date(2026, 10, 30)),
        ("2026-12-01 ~ 2026-12-10", date(2026, 12, 1), date(2026, 12, 10)),
        ("2026/12/1(화)~12/10(목)", date(2026, 12, 1), date(2026, 12, 10)),
        ("신청기간: 2026. 11. 3.(화) ~ 11. 13.(금)", date(2026, 11, 3), date(2026, 11, 13)),
        (
            "접수기간 : 2026. 12. 1.(화) 09:00부터 2026. 12. 18.(금) 18:00까지",
            date(2026, 12, 1),
            date(2026, 12, 18),
        ),
        ("2026.12.1.∼2026.12.18.", date(2026, 12, 1), date(2026, 12, 18)),
        ("2026.12.1.-12.18.", date(2026, 12, 1), date(2026, 12, 18)),
        # 원문의 요일이 틀려도(10.11은 일요일) 연도가 적혀 있으면 적힌 대로 읽는다.
        ("2026.9.14(월) ～ 10.11(금)", date(2026, 9, 14), date(2026, 10, 11)),
    ],
)
def test_range_with_a_written_year(quote, start, end):
    assert dates(quote) == (start, end)


def test_end_without_a_year_follows_the_start_year():
    assert dates("2026. 11. 27.(금) ~ 12. 6.(일)") == (date(2026, 11, 27), date(2026, 12, 6))


def test_end_before_the_start_rolls_over_to_the_next_year():
    assert dates("2026.12.20. ~ 1.5.") == (date(2026, 12, 20), date(2027, 1, 5))
    assert dates("2026년 12월 14일 ~ 1월 4일") == (date(2026, 12, 14), date(2027, 1, 4))


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        # PR #19 리뷰의 예시: 물려받는 해에는 없고 해를 넘기면 있는 2월 29일
        ("2027.12.20. ~ 2.29.", (date(2027, 12, 20), date(2028, 2, 29))),
        ("2.29. ~ 2029.1.5.", (date(2028, 2, 29), date(2029, 1, 5))),
        # 해를 넘긴 뒤에도 없는 날짜는 None
        ("2026.12.20. ~ 2.29.", (date(2026, 12, 20), None)),
        ("2.29. ~ 2028.1.5.", (None, date(2028, 1, 5))),
        # 해를 넘기지 않는 2월 29일
        ("2028.2.1. ~ 2.29.", (date(2028, 2, 1), date(2028, 2, 29))),
        ("2.29. ~ 2028.3.5.", (date(2028, 2, 29), date(2028, 3, 5))),
        ("2027.2.1. ~ 2.29.", (date(2027, 2, 1), None)),
        # 시작이 없는 날짜여도 마감의 해 넘김은 월·일 순서로 정해진다
        ("2026.2.30. ~ 1.5.", (None, date(2027, 1, 5))),
    ],
)
def test_rollover_is_decided_by_month_and_day_before_the_date_is_built(quote, expected):
    assert dates(quote) == expected


def test_rollover_to_a_leap_day_with_the_year_from_the_published_date():
    assert dates("12.20. ~ 2.29.", published=date(2027, 12, 1)) == (
        date(2027, 12, 20),
        date(2028, 2, 29),
    )


def test_start_without_a_year_follows_the_end_year():
    assert dates("12.1. ~ 2026.12.18.") == (date(2026, 12, 1), date(2026, 12, 18))
    assert dates("12.20. ~ 2027.1.5.") == (date(2026, 12, 20), date(2027, 1, 5))


@pytest.mark.parametrize(
    ("quote", "end"),
    [
        ("12월 1일(화) ~ 18일(금)", date(2026, 12, 18)),
        ("12월 1일부터 18일까지", None),  # 범위 표지(~)가 없으면 일만 적은 마감으로 읽지 않는다
        ("12.1.(화) ~ 18.(금)", date(2026, 12, 18)),
    ],
)
def test_end_written_as_a_day_only(quote, end):
    published = date(2026, 11, 25)

    assert dates(quote, published=published) == (date(2026, 12, 1), end)


@pytest.mark.parametrize("quote", ["12월 28일 ~ 3일", "12월 1일 ~ 3일간", "12월 1일 ~ 7일 이내"])
def test_day_only_end_that_may_not_be_a_date_is_not_guessed(quote):
    start, end = dates(quote, published=date(2026, 11, 25))

    assert end is None
    assert start in (None, date(2026, 12, 1), date(2026, 12, 28))


# ---------- 작은따옴표 없이 적은 두 자리 연도 ----------


@pytest.mark.parametrize(
    ("quote", "start", "end"),
    [
        ("26.12.1. ~ 26.12.10.", date(2026, 12, 1), date(2026, 12, 10)),
        ("26. 3. 2.(월) ~ 3. 20.(금)", date(2026, 3, 2), date(2026, 3, 20)),
        ("25. 12. 5.(금)까지", None, date(2025, 12, 5)),
        ("20. 1. 2. ~ 39. 1. 5.", date(2020, 1, 2), date(2039, 1, 5)),
    ],
)
def test_two_digit_year_without_an_apostrophe_is_read(quote, start, end):
    assert dates(quote) == (start, end)


def test_two_digit_year_is_used_instead_of_the_published_year():
    # 게시일이 기간보다 뒤여도 구절에 적힌 연도를 따른다. 연도를 버리면 3월이 다음 해가 된다.
    published = date(2026, 4, 1)

    assert dates("26. 3. 2. ~ 3. 20.", published=published) == (
        date(2026, 3, 2),
        date(2026, 3, 20),
    )
    assert dates("3. 2. ~ 3. 20.", published=published) == (date(2027, 3, 2), date(2027, 3, 20))


@pytest.mark.parametrize(
    ("quote", "end"),
    [
        # 20~39가 아니면 연도로 보지 않는다. 뒤의 월·일만 읽고 연도는 게시일에서 정한다.
        ("19. 3. 2.까지", date(2026, 3, 2)),
        ("40. 3. 2.까지", date(2026, 3, 2)),
        # 뒤에 월과 일이 함께 오지 않으면 연도가 아니다. "3. 20."이 날짜이고 "18. 00"은 시각이다.
        ("3. 20. 18. 00까지", date(2026, 3, 20)),
        # 네 자리 연도 앞의 두 자리 수는 연도가 아니다(목록 번호).
        ("21. 2026. 3. 2.까지", date(2026, 3, 2)),
    ],
)
def test_other_two_digit_numbers_are_not_a_year(quote, end):
    assert dates(quote, published=date(2026, 1, 10)) == (None, end)


def test_two_digit_year_range_is_shared_with_the_label_check():
    assert period_label.SHORT_YEARS is SHORT_YEARS
    assert (SHORT_YEARS.start, SHORT_YEARS.stop) == (20, 40)


# ---------- 날짜가 하나인 구절 ----------


@pytest.mark.parametrize(
    "quote",
    [
        "~ 2026.12.18.(금) 16시 까지",
        "신청기한: 2026.12.18.(금) 16:00까지",
        "지원마감: 2026년 12월 18일",
        "제출기한 2026. 12. 18.(금), 12:00까지",
        "2026.12.18.",
    ],
)
def test_single_date_is_the_deadline(quote):
    assert dates(quote) == (None, date(2026, 12, 18))


@pytest.mark.parametrize(
    "quote",
    [
        "2026.3.2.(월)부터 예산 소진 시까지",
        "2026. 3. 2.(월) 10:00부터",
        "2026년 3월 2일 9시 30분부터 선착순",
        "2026.3.2.(월) ~",
        "2026.3.2.(월) ~ 예산 소진 시",
        "2026.3.2. 이후 상시 접수",
    ],
)
def test_single_date_followed_by_a_start_mark_is_the_start(quote):
    assert dates(quote) == (date(2026, 3, 2), None)


@pytest.mark.parametrize(
    "quote",
    [
        "신청 시작: 2026. 3. 2.",
        "접수 시작일 2026.3.2.(월)",
        "2026. 3. 2.(월) 접수 시작",
        "2026. 3. 2.(월) 오전 10시부터",
    ],
)
def test_single_date_with_a_start_word_is_the_start(quote):
    assert dates(quote) == (date(2026, 3, 2), None)


@pytest.mark.parametrize(
    "quote",
    [
        # "부터"가 날짜 앞에 있으면 그 날짜는 마감이다.
        "공고일부터 2026. 12. 18.(금)",
        # "까지"나 "마감"이 있으면 "시작"이 있어도 마감이다.
        "접수 시작 후 2026. 12. 18. 마감",
        "접수 시작일과 관계없이 2026. 12. 18.(금)까지",
        "공고일부터 2026. 12. 18.(금)까지",
    ],
)
def test_single_date_with_an_end_word_stays_the_deadline(quote):
    assert dates(quote) == (None, date(2026, 12, 18))


# ---------- 날짜로 읽지 않는 것 ----------


@pytest.mark.parametrize(
    "quote",
    [
        "1월중(예정)",
        "현재 ~ 등록금 납부 2일전",
        "상시모집",
        "매 학기 초 별도 공지",
        "18:00까지",
        "10시 ~ 17시",
        "2026학년도 2학기",
        "12월 중",
    ],
)
def test_quote_without_a_date_keeps_only_the_text(quote):
    assert parse_period(quote) == ApplicationPeriod(start=None, end=None, text=quote)


@pytest.mark.parametrize(
    "quote",
    [
        "1차 2026.3.2.~3.13. / 2차 2026.9.1.~9.11.",
        "2026.12.1.~12.18. (서류 제출은 12.22.까지)",
        "2026.12.1.~12.18. (직전학기 평점 3.5 이상)",
    ],
)
def test_three_or_more_dates_are_not_guessed(quote):
    assert dates(quote) == (None, None)


@pytest.mark.parametrize(
    "quote",
    [
        "2026.12.1. 공고, 2026.12.18. 발표",
        "2026.12.1.(화) 접수 시작 안내 및 유의사항은 붙임 문서를 참고 바랍니다 ~ 2026.12.18.",
    ],
)
def test_two_dates_that_are_not_one_range_are_not_guessed(quote):
    assert dates(quote) == (None, None)


def test_time_and_weekday_are_not_read_as_dates():
    quote = "2026. 12. 1.(화) 10:00 ~ 12. 5.(토) 17:00"

    assert dates(quote) == (date(2026, 12, 1), date(2026, 12, 5))


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        ("2026.2.30. ~ 2026.3.5.", (None, date(2026, 3, 5))),
        ("2026.2.20. ~ 2026.2.30.", (date(2026, 2, 20), None)),
        ("~ 2027.2.29.까지", (None, None)),
        ("~ 2028.2.29.까지", (None, date(2028, 2, 29))),
        ("2026.13.1. ~ 2026.13.10.", (None, None)),
    ],
)
def test_date_not_on_the_calendar_is_none(quote, expected):
    assert dates(quote) == expected


def test_start_after_end_clears_both_and_keeps_the_text():
    quote = "2026.12.18. ~ 2026.12.1."

    assert parse_period(quote) == ApplicationPeriod(start=None, end=None, text=quote)


# ---------- 연도가 없는 구절: 게시일 ----------


@pytest.mark.parametrize(
    ("published", "quote", "expected"),
    [
        # 게시월과 같은 달, 뒤의 달 → 게시일의 해
        (date(2026, 12, 8), "12.1.(화) ~ 12.18.(금)", (date(2026, 12, 1), date(2026, 12, 18))),
        (date(2026, 9, 28), "10.6.(화) ~ 10.26.(월)", (date(2026, 10, 6), date(2026, 10, 26))),
        # 게시월보다 앞선 달 → 다음 해
        (date(2026, 12, 8), "1.4.(월) ~ 1.15.(금)", (date(2027, 1, 4), date(2027, 1, 15))),
        (date(2026, 12, 28), "~ 1.15.(금) 16시까지", (None, date(2027, 1, 15))),
        # 시작은 게시일의 해, 마감은 해를 넘김
        (date(2026, 12, 8), "12.20. ~ 1.5.", (date(2026, 12, 20), date(2027, 1, 5))),
        (date(2026, 11, 2), "~11.15.(일) 23:59 까지", (None, date(2026, 11, 15))),
        (date(2026, 11, 2), "11월 9일부터", (date(2026, 11, 9), None)),
    ],
)
def test_year_comes_from_the_published_date(published, quote, expected):
    assert dates(quote, published=published) == expected


def test_written_year_wins_over_the_published_date():
    assert dates("2027.1.4. ~ 1.15.", published=date(2026, 12, 8)) == (
        date(2027, 1, 4),
        date(2027, 1, 15),
    )


def test_published_date_wins_over_the_title_year():
    # 제목은 다음 해 장학생 선발이지만 접수는 게시한 해에 한다.
    period = dates(
        "10월 6일 ~ 10월 26일", published=date(2026, 9, 28), title="2027년 장학생 선발 안내"
    )

    assert period == (date(2026, 10, 6), date(2026, 10, 26))


# ---------- 연도가 없는 구절: 게시일도 없음 ----------


def test_weekday_picks_the_year_before_the_title_year():
    # 2026-10-06은 화요일, 2026-10-26은 월요일이다. 2027년에는 수요일, 화요일이다.
    period = dates("10월 6일(화) ~ 10월 26일(월)", title="2027년 아산사회복지재단 장학생 선발")

    assert period == (date(2026, 10, 6), date(2026, 10, 26))


def test_weekday_confirms_the_title_year():
    period = dates("12.1.(화) ~ 12.18.(금)", title="2026학년도 2학기 장학생 모집")

    assert period == (date(2026, 12, 1), date(2026, 12, 18))


def test_weekday_that_fits_neither_year_gives_no_date():
    # 2026-12-01은 화요일, 2025-12-01은 월요일
    assert dates("12.1.(금) ~ 12.18.(금)", title="2026학년도 장학생 모집") == (None, None)


def test_weekdays_that_disagree_with_each_other_give_no_date():
    # 시작 요일은 2026년, 마감 요일은 어느 해에도 맞지 않는다.
    assert dates("12.1.(화) ~ 12.18.(수)", title="2026학년도 장학생 모집") == (None, None)


def test_weekday_on_the_end_only_is_enough():
    assert dates("~ 12.18.(금) 16시까지", title="2026학년도 2학기 장학생 모집") == (
        None,
        date(2026, 12, 18),
    )
    assert dates("10월 6일 ~ 10월 26일(월)", title="2027년 장학생 선발") == (
        date(2026, 10, 6),
        date(2026, 10, 26),
    )


@pytest.mark.parametrize(
    ("quote", "title", "body"),
    [
        ("12.1. ~ 12.18.", "2026학년도 2학기 장학생 모집", None),
        ("~ 12.18. 16시까지", "2026학년도 2학기 장학생 모집", None),
        ("12월 1일부터", "2026학년도 2학기 장학생 모집", None),
        ("12.1. ~ 12.18.", "2026-2학기·2027-1학기 장학생 모집", None),
        ("12.1. ~ 12.18.", "장학생 모집", "2026학년도 2학기 재학생"),
        # 60건에서 1년 틀리게 읽혔던 모양: 제목은 2027년, 접수는 2026년 10월
        ("접수 기한(10월 26일 23시 59분) 종료 후 제출서류는 무효", "2027년 장학생 선발", None),
    ],
)
def test_without_published_date_and_weekday_the_year_is_not_guessed(quote, title, body):
    # 요일이 없으면 제목·본문의 연도가 신청 연도인지 확인할 방법이 없다.
    assert parse_period(quote, title=title, body=body) == (
        ApplicationPeriod(start=None, end=None, text=quote)
    )


def test_body_year_is_used_only_when_the_title_has_none():
    assert dates("12.1.(화) ~ 12.18.(금)", title="장학생 모집", body="2026학년도 2학기 재학생") == (
        date(2026, 12, 1),
        date(2026, 12, 18),
    )
    # 2023-12-01은 금요일이다. 제목에 연도가 있으면 본문의 연도(2024, 그 전 해 2023)는 보지 않는다.
    assert dates("~ 12.1.(금)까지", title="장학생 모집", body="2024년 소득 기준") == (
        None,
        date(2023, 12, 1),
    )
    assert dates("~ 12.1.(금)까지", title="2026학년도 장학생 모집", body="2024년 소득 기준") == (
        None,
        None,
    )


def test_body_with_several_years_needs_a_weekday_that_fits_one_year():
    body = "2026학년도 2학기 재학생. 2025년 건강보험료 기준."

    assert dates("12.1.(화) ~ 12.18.(금)", title="장학생 모집", body=body) == (
        date(2026, 12, 1),
        date(2026, 12, 18),
    )


def test_no_published_date_and_no_year_anywhere_gives_no_date():
    quote = "10월 6일(화) ~ 10월 26일(월)"

    assert parse_period(quote, title="장학생 선발 안내", body="신청서를 제출") == (
        ApplicationPeriod(start=None, end=None, text=quote)
    )


# ---------- 원문 ----------


@pytest.mark.parametrize("quote", [None, "", "   ", "\n\t", 20261201])
def test_missing_quote_gives_an_empty_period(quote):
    assert parse_period(quote) == ApplicationPeriod()


def test_text_is_the_quote_without_outer_whitespace():
    period = parse_period("  신청기간: 2026.12.1.(화) ~ 12.18.(금)\n")

    assert period.text == "신청기간: 2026.12.1.(화) ~ 12.18.(금)"


# ---------- 후보 고르기 ----------


def test_choose_takes_the_first_candidate_with_a_date():
    period = choose_period(
        ["~ 2026.11.12.(목) 12:00 까지", "2026. 11. 3.(화) ~ 11. 13.(금)"],
    )

    assert period == ApplicationPeriod(
        start=None, end=date(2026, 11, 12), text="~ 2026.11.12.(목) 12:00 까지"
    )


def test_choose_skips_a_candidate_without_a_date_when_a_later_one_has_it():
    period = choose_period(["추후 공지", None, "  ", "2026.12.1. ~ 12.18."])

    assert period == ApplicationPeriod(
        start=date(2026, 12, 1), end=date(2026, 12, 18), text="2026.12.1. ~ 12.18."
    )


def test_choose_keeps_the_first_text_when_no_candidate_has_a_date():
    assert choose_period(["상시모집", "1월중(예정)"]) == ApplicationPeriod(text="상시모집")


@pytest.mark.parametrize("quotes", [[], [None], ["", "  "]])
def test_choose_without_candidates_gives_an_empty_period(quotes):
    assert choose_period(quotes) == ApplicationPeriod()


def test_choose_passes_the_context_to_the_parser():
    period = choose_period(["1.4.(월) ~ 1.15.(금)"], published=date(2026, 12, 8))

    assert (period.start, period.end) == (date(2027, 1, 4), date(2027, 1, 15))


# ---------- 게시일 읽기 ----------


def test_published_date_in_the_contract_form_is_read():
    assert parse_published_date("2023-12-08") == date(2023, 12, 8)
    assert parse_published_date(" 2026-12-09 ") == date(2026, 12, 9)


@pytest.mark.parametrize(
    "value", [None, "", "2026-2-30", "2026-02-30", "12.8.", "2026/12/08", "20261208", 20261208]
)
def test_published_date_in_another_form_is_none(value):
    assert parse_published_date(value) is None


# ---------- 계약 ----------


@pytest.mark.parametrize(
    "quote",
    [
        "2026. 5. 6.(수) 10시 ~ 5. 22.(금) 17시",
        "~ 2026.12.18.(금) 16시 까지",
        "2026.3.2.(월)부터 예산 소진 시까지",
        "상시모집",
        "2026.12.18. ~ 2026.12.1.",
    ],
)
def test_parsed_period_passes_the_contract_validator_unchanged(quote):
    period = parse_period(quote)
    start = None if period.start is None else period.start.isoformat()
    end = None if period.end is None else period.end.isoformat()

    checked = validate_application_period(start, end, period.text)

    assert checked.cleared == ()
    assert (checked.start, checked.end, checked.text) == (start, end, period.text)
