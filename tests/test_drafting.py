"""라벨 초안 규칙: field → 라벨, 키워드, 개인 표시, 초안과 검수의 비교.

문장은 전부 테스트용으로 지은 것이다(실제 공고 문장을 넣지 않는다).
"""

import random
import re

import pytest

from src.training.data.drafting import (
    FIELD_LABELS,
    compare_review,
    fake_contacts,
    has_personal_identifier,
    keyword_labels,
    labels_for_condition,
    sort_labels,
)
from src.training.data.labels import LABELS

# 조건 추출 응답의 field 11개(계약 문서). other만 키워드로 정한다.
CONTRACT_FIELDS = {
    "grade",
    "cumulativeGpa",
    "previousSemesterGpa",
    "department",
    "enrollmentStatus",
    "incomeBracket",
    "residenceAddress",
    "age",
    "gender",
    "volunteerHours",
    "other",
}


def test_every_contract_field_has_a_rule():
    assert set(FIELD_LABELS) | {"other"} == CONTRACT_FIELDS
    assert set(FIELD_LABELS.values()) <= set(LABELS)


@pytest.mark.parametrize(
    ("field", "label"),
    [
        ("previousSemesterGpa", "ACADEMIC"),
        ("enrollmentStatus", "ACADEMIC"),
        ("incomeBracket", "FINANCIAL"),
        ("residenceAddress", "PERSONAL_ELIGIBILITY"),
        ("age", "PERSONAL_ELIGIBILITY"),
        ("volunteerHours", "ACTIVITY"),
    ],
)
def test_structured_field_maps_to_one_label_whatever_the_text(field, label):
    assert labels_for_condition(field, "서류를 기한 내 제출한 자") == [label]


@pytest.mark.parametrize(
    ("text", "labels"),
    [
        ("다른 장학금과 중복 수혜가 아닌 자", ["FINANCIAL"]),
        ("기초생활 수급 가구이거나 차상위 계층인 학생", ["FINANCIAL"]),
        ("국가보훈 대상자의 자녀", ["PERSONAL_ELIGIBILITY"]),
        ("다문화 가정의 학생", ["PERSONAL_ELIGIBILITY"]),
        ("지도 교수의 추천을 받은 자", ["ADMINISTRATIVE"]),
        ("공모전 수상 실적이 있는 자", ["ACTIVITY"]),
        ("신청 기간 안에 접수한 자", ["PERIOD"]),
        ("지난 학기에 12학점 넘게 이수한 저소득 가정 학생",
         ["ACADEMIC", "FINANCIAL", "PERSONAL_ELIGIBILITY"]),
    ],
)
def test_other_field_uses_keywords(text, labels):
    assert labels_for_condition("other", text) == labels


def test_other_field_without_keyword_is_other():
    assert labels_for_condition("other", "품행이 바르고 성실한 자") == ["OTHER"]
    assert labels_for_condition("other", "주 10시간 이상 일할 수 있는 자") == ["OTHER"]


def test_year_notation_and_resident_registration_are_not_academic():
    assert labels_for_condition("other", "2026학년도에 선발하는 자") == ["OTHER"]
    assert labels_for_condition("other", "해당 시에 주민등록을 둔 자") == [
        "PERSONAL_ELIGIBILITY"
    ]


def test_unknown_field_is_an_error():
    with pytest.raises(ValueError):
        labels_for_condition("income", "소득 3구간 이하")


@pytest.mark.parametrize(
    ("text", "labels"),
    [
        ("제출 서류: 재학증명서 1부", ["ADMINISTRATIVE"]),
        ("신청 기간: 5월 6일부터 5월 20일", ["PERIOD"]),
        ("5월 20일까지 제출하여야 한다", ["ADMINISTRATIVE", "PERIOD"]),
        ("1인당 지급액은 100만원이다", []),
        ("문의는 장학 담당 부서로 한다", []),
        # 좁은 규칙이라 자격 낱말만으로는 붙지 않는다
        ("직전 학기 평점이 높은 학생", []),
    ],
)
def test_keyword_labels_only_give_administrative_and_period(text, labels):
    assert keyword_labels(text) == labels


def test_sort_labels_orders_like_labels_and_removes_duplicates():
    assert sort_labels(["PERIOD", "ACADEMIC", "PERIOD"]) == ["ACADEMIC", "PERIOD"]
    assert sort_labels([]) == []

    with pytest.raises(KeyError):
        sort_labels(["ELIGIBILITY"])


@pytest.mark.parametrize(
    "text",
    [
        "컴퓨터공학과 202012345 선발",
        "김*수 3학년",
        "홍○○ 경영학과",
        "2020***** 선발",
        "000101-3****** 확인",
    ],
)
def test_personal_identifier_is_found(text):
    assert has_personal_identifier(text)


@pytest.mark.parametrize(
    "text",
    [
        "직전 학기 평점 3.5 이상인 자",
        "신청 기간: 2026. 5. 6. ~ 2026. 5. 20.",
        "접수 마감 20260520 18시",
        "문의 031-000-0000",
        "장학금* 지급 기준은 아래와 같다",
        "선발한다 ○ 다음 항목",
        "계속 지원한다○ 다음 항목",
    ],
)
def test_ordinary_text_has_no_personal_identifier(text):
    assert not has_personal_identifier(text)


def shape(text: str) -> str:
    """숫자는 9, 영문 소문자는 a, 대문자는 A로 바꾼 모양."""
    text = re.sub(r"[0-9]", "9", text)
    text = re.sub(r"[a-z]", "a", text)
    return re.sub(r"[A-Z]", "A", text)


@pytest.mark.parametrize(
    "text",
    [
        "문의: 장학 담당 031-000-1234",
        "문의 02) 1234-5678 (평일 9시~18시)",
        "담당자 휴대전화 010.1234.5678",
        "(031) 123-4567 또는 (031) 123-4568",
        "서류는 sample.name01@example.ac.kr 로 보낸다",
        "문의 Help_Desk@Example.com, 전화 02-123-4567",
    ],
)
def test_fake_contacts_keep_the_format_and_change_the_values(text):
    faked, count = fake_contacts(text, random.Random(1))

    assert count >= 1
    assert faked != text
    assert shape(faked) == shape(text)
    # 한글과 기호는 그대로다
    assert re.sub(r"[0-9A-Za-z]", "", faked) == re.sub(r"[0-9A-Za-z]", "", text)


def test_fake_phone_keeps_the_area_code_and_separators():
    faked, count = fake_contacts("문의 031-000-1234", random.Random(3))

    assert count == 1
    assert re.fullmatch(r"문의 031-\d{3}-\d{4}", faked)
    assert faked != "문의 031-000-1234"


def test_fake_email_keeps_the_domain_ending():
    faked, count = fake_contacts("sample.name01@example.ac.kr", random.Random(3))

    assert count == 1
    assert re.fullmatch(r"[a-z]{6}\.[a-z]{4}\d{2}@[a-z]{7}\.ac\.kr", faked)
    assert not faked.startswith("sample.name01")
    assert "@example." not in faked


def test_fake_contacts_are_random_not_a_fixed_value():
    text = "문의 031-000-1234"
    values = {fake_contacts(text, random.Random(seed))[0] for seed in range(20)}

    assert len(values) > 10
    assert "문의 031-000-0000" not in values

    # 한 글 안의 두 번호도 서로 다른 값이 된다
    faked, count = fake_contacts("02-123-4567, 02-123-4567", random.Random(5))
    first, second = faked.split(", ")
    assert count == 2
    assert first != second


def test_fake_contacts_give_the_same_result_for_the_same_seed():
    text = "문의 031-000-1234, sample@example.com"

    assert fake_contacts(text, random.Random(7)) == fake_contacts(text, random.Random(7))


@pytest.mark.parametrize(
    "text",
    [
        "신청 기간: 2026. 5. 6. ~ 2026. 5. 20.",
        "2025-2026 동계 방학 근로",
        "직전 학기 평점 3.5 이상, TOEIC 800점 이상",
        "접수 마감 20260520 18시",
        "선발 인원 120명, 1인당 2,000,000원",
        "대표번호 1500-1234",
        "홈페이지 www.example.ac.kr 공지 참고",
    ],
)
def test_text_without_phone_or_email_is_unchanged(text):
    assert fake_contacts(text, random.Random(1)) == (text, 0)


def test_compare_review_counts_kept_removed_added_per_label():
    draft = [["ACADEMIC"], ["ACADEMIC", "FINANCIAL"], [], ["PERIOD"]]
    reviewed = [["ACADEMIC"], ["FINANCIAL"], ["ACADEMIC"], ["PERIOD", "ADMINISTRATIVE"]]

    result = compare_review(draft, reviewed)

    assert list(result) == LABELS
    assert result["ACADEMIC"] == {
        "draft": 2,
        "reviewed": 2,
        "kept": 1,
        "removed": 1,
        "added": 1,
        "draft_precision": 0.5,
        "draft_recall": 0.5,
    }
    assert result["FINANCIAL"]["kept"] == 1
    assert result["FINANCIAL"]["draft_precision"] == 1.0
    assert result["ADMINISTRATIVE"]["added"] == 1
    assert result["ADMINISTRATIVE"]["draft_precision"] is None
    assert result["ADMINISTRATIVE"]["draft_recall"] == 0.0


def test_compare_review_gives_none_when_a_label_never_appears():
    result = compare_review([[]], [[]])

    assert result["OTHER"]["draft_precision"] is None
    assert result["OTHER"]["draft_recall"] is None


def test_compare_review_needs_the_same_number_of_rows():
    with pytest.raises(ValueError):
        compare_review([["ACADEMIC"]], [])
