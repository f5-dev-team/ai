"""priority 규칙: 조건 하나 → 등급(1, 2, 3, None).

예시 구절은 12/9 기준 공고 60건의 저장 결과에서 나온 표현을 줄여 옮긴 것이다.
"""

import time

import pytest

from src.service.modules.document_analysis.contract_validator import (
    PRIORITIES,
    validate_requirements,
)
from src.service.modules.document_analysis.postprocess import _DOCUMENT
from src.service.modules.document_analysis.priority import (
    _DOCUMENT_NAME,
    CORE,
    DOCUMENT_NAMES,
    PREFERRED,
    REQUIRED,
    assign_priority,
    with_priority,
)
from src.service.modules.document_analysis.schemas import Requirement


def text(quote: str | None, description: str = "조건 설명", **changes) -> Requirement:
    values = {
        "field": "other",
        "operator": "TEXT",
        "expected_value": None,
        "required": True,
        "description": description,
        "source_quote": quote,
    }
    values.update(changes)
    return Requirement(**values)


def test_grades_are_within_the_contract():
    assert {CORE, REQUIRED, PREFERRED} == PRIORITIES


# ---------- 1: 대상 여부를 가르는 핵심 조건 ----------


@pytest.mark.parametrize(
    "quote",
    [
        "국가유공자 또는 북한이탈주민",
        "국가보훈대상자(본인 및 유가족)",
        "독립유공자 후손",
        "기초생활수급자",
        "기초 생활 수급자 및 차상위 계층",
        "직전학기 한국장학재단 학자금지원구간 복지자격(기초생활수급자, 차상위계층)인 자",
        "기초생활수급자, 차상위계층, 한부모가족",
        "한국장학재단 학자금 지원구간 5구간 이내 대학생 또는 자립준비청년",
        "조손가정, 소년·소녀 가장, 다문화가정, 다자녀가정",
        "정부기관의 보호결정을 받은 북한이탈청소년",
        "재학 중인 장애학생",
        "본인의 장애 정도가 심한 학생",
        "대한민국 국적보유자",
        "대한민국국적을소지한자중지원대상대학의재학생",
        "1학년~4학년 8학기 이내 재학 중인 순수 외국인 유학생",
        "산업재해보상보험법에 의한 사망 혹은 장해등급 1~12급 노동자의 자녀",
        "산재 근로자의 자녀",
        "선원법 제3조 적용선박에 승선 및 하선한 선원 및 그 가족",
    ],
)
def test_target_group_condition_is_core(quote):
    assert assign_priority(text(quote)) == CORE


@pytest.mark.parametrize(
    ("operator", "expected"),
    [("TEXT", None), ("EQ", "서울특별시 은평구"), ("IN", ["부산광역시", "울산광역시"])],
)
def test_required_residence_condition_is_core(operator, expected):
    requirement = text(
        "공고일 현재 1년 이상 계속 거주",
        field="residenceAddress",
        operator=operator,
        expected_value=expected,
    )

    assert assign_priority(requirement) == CORE


def test_target_group_word_makes_a_value_condition_core():
    requirement = text(
        "재학 중인 외국인 유학생",
        field="enrollmentStatus",
        operator="EQ",
        expected_value="ENROLLED",
    )

    assert assign_priority(requirement) == CORE


# ---------- 2: 나머지 필수 ----------


@pytest.mark.parametrize(
    ("field", "operator", "expected", "quote"),
    [
        ("grade", "GTE", 3, "3학년 이상"),
        ("previousSemesterGpa", "GTE", 3.5, "직전 학기 평점 3.5 이상"),
        ("enrollmentStatus", "EQ", "ENROLLED", "재학생"),
        ("incomeBracket", "LTE", 8, "학자금 지원구간 8구간 이하"),
        ("department", "TEXT", None, "간호학과 재학생"),
        ("age", "LTE", 39, "만 39세 이하"),
        ("other", "TEXT", None, "지도교수 추천을 받은 자"),
    ],
)
def test_other_required_condition_is_second(field, operator, expected, quote):
    requirement = text(quote, field=field, operator=operator, expected_value=expected)

    assert assign_priority(requirement) == REQUIRED


@pytest.mark.parametrize(
    ("quote", "description"),
    [
        # 제외 나열 속의 낱말
        (
            "휴학생, 초과 학기자, 근로 불성실자, 외국인, 졸업(수료)생 등",
            "휴학생, 초과 학기자, 외국인 등은 지원할 수 없다",
        ),
        ("관공선 선원", "관공선 선원은 지원할 수 없다"),
        ("선원법(제3조) 적용 제외 선박", "선원법 제3조 적용 제외 선박"),
        ("국가근로장학금 부정수급자", "부정수급자는 지원할 수 없다"),
        # 다른 장학금과의 관계
        ("북한이탈주민지원재단을 제외한 타 재단 장학금 수혜자 제외", "타 장학금 수혜자 제외"),
        ("기타 외국인 가사곤란 장학금과 중복 지급 불가", "중복 지급할 수 없다"),
        ("국가유공자 장학금과 이중 수혜 시 감액", "이중 수혜 시 감액"),
        # 지켜야 할 일
        ("근로기관 관리자 또는 장애대학생과이해관계금지", "이해관계가 있으면 안 된다"),
        ("부산·울산·경남지역 거주 대학생만 참석 필수.", "인문학강의 참석이 필수이다"),
        # 근로 시간 한도
        ("장애인, 다문화·탈북가정 자녀는 학기당 최대 800시간 근로 가능", "800시간까지 근로"),
        # 선발 순서
        ("기초차상위->1분위->...->8분위", "소득분위순으로 선발한다"),
        # 서류 이름
        ("기초생활수급자 또는 차상위계층 증명서(대상자에 한함)", "기초생활수급자인 경우"),
        ("장애인복지카드(장애인증명서) 사본 1부", "장애인증명서 사본이 필요하다"),
        ("한부모가정 증명서 1부", "한부모가정 증명서가 필요하다"),
    ],
)
def test_target_group_word_outside_a_target_statement_stays_second(quote, description):
    assert assign_priority(text(quote, description)) == REQUIRED


@pytest.mark.parametrize(
    "quote",
    [
        # 다른 낱말의 가운데가 대상 집단 낱말처럼 보이는 경우
        "아산재단에서 선정한 대학에서 의생명과학분야 관련 학과에 재학 중",
        "아산재단의 지원대상 4년제 대학에 재학 중",
    ],
)
def test_word_inside_another_word_is_not_a_target_group(quote):
    assert assign_priority(text(quote)) == REQUIRED


@pytest.mark.parametrize(
    "quote",
    ["학자금지원구간 복지자격(기초생활수급자)인 자", "차상위계층으로 지원금지급 대상인 자"],
)
def test_word_inside_another_word_is_not_a_prohibition(quote):
    assert assign_priority(text(quote)) == CORE


def test_residence_condition_that_is_an_obligation_stays_second():
    requirement = text(
        "부산·울산·경남지역 거주 대학생만 참석 필수.",
        field="residenceAddress",
        operator="IN",
        expected_value=["부산광역시"],
    )

    assert assign_priority(requirement) == REQUIRED


def test_exclusion_written_only_in_the_description_stays_second():
    # 인용문은 목록의 한 항목이고, 제외라는 말은 목록 제목에 있어 설명에만 드러난다.
    assert assign_priority(text("외국인", "외국인은 지원할 수 없다")) == REQUIRED
    assert assign_priority(text("외국인", "외국인 유학생")) == CORE


@pytest.mark.parametrize(
    "description",
    [
        "선발제외대상: 외국인",
        # "결격", "제한"은 제외 표지 정규식에 없다. 제목 모양으로 알아본다.
        "장학생 결격 사유: 외국인",
        "지원 제한 대상: 외국인",
    ],
)
def test_item_under_an_exclusion_title_stays_second(description):
    # 후처리가 제외 제목 아래의 항목에 붙이는 설명("제목: 인용문")
    assert assign_priority(text("외국인", description)) == REQUIRED


@pytest.mark.parametrize("description", ["지원 자격: 외국인", "지원 대상: 외국인 유학생"])
def test_title_that_is_not_an_exclusion_title_does_not_lower_the_grade(description):
    assert assign_priority(text("외국인", description)) == CORE


# ---------- 3: 우대·가점 ----------


@pytest.mark.parametrize(
    "requirement",
    [
        text("봉사활동 실적 우수자 우대", required=False),
        text("국가유공자 자녀 우선 선발", required=False),
        text("기초생활수급자", required=False),
        text(None, required=False),
        text(
            "은평구 거주자 가점",
            field="residenceAddress",
            required=False,
        ),
        text("3학년 이상", field="grade", operator="GTE", expected_value=3, required=False),
    ],
)
def test_optional_condition_is_third_whatever_it_says(requirement):
    assert assign_priority(requirement) == PREFERRED


# ---------- null: 정하지 못함 ----------


@pytest.mark.parametrize("quote", [None, "", "   ", "\n\t"])
def test_required_condition_without_a_quote_has_no_grade(quote):
    assert assign_priority(text(quote)) is None


@pytest.mark.parametrize(
    "quote",
    [
        "국가유공자 자녀 우선 선발",
        "기초생활수급자 우대",
        "3학년 이상, 저소득층 가산점",
    ],
)
def test_required_condition_with_a_preference_mark_has_no_grade(quote):
    # 필수로 남았는데 구절에 우대·가점 표지가 있다. 2인지 3인지 규칙으로 정하지 못한다.
    assert assign_priority(text(quote)) is None


# ---------- 성질 ----------


def test_with_priority_returns_a_copy_and_leaves_the_input_alone():
    original = text("국가유공자 본인 또는 자녀")

    graded = with_priority(original)

    assert graded.priority == CORE
    assert original.priority is None
    assert graded.model_dump(exclude={"priority"}) == original.model_dump(exclude={"priority"})


def test_with_priority_overwrites_an_existing_grade():
    assert with_priority(text("3학년 이상", priority=1)).priority == REQUIRED


def test_same_requirement_always_gets_the_same_grade():
    requirement = text("기초생활수급자 및 차상위계층")

    assert {assign_priority(requirement) for _ in range(5)} == {CORE}


def test_every_grade_passes_the_contract_validator():
    graded = [
        with_priority(text("국가유공자 자녀")),
        with_priority(text("지도교수 추천을 받은 자")),
        with_priority(text("봉사활동 우수자 우대", required=False)),
        with_priority(text(None)),
    ]

    result = validate_requirements(graded, True, set())

    assert result.rejected == []
    assert [requirement.priority for requirement in result.requirements] == [1, 2, 3, None]


# ---------- 서류 이름 검사 (PR #19 리뷰: 긴 구절에서 검색 시간이 제곱으로 늘던 것) ----------


def test_document_names_are_the_same_words_as_the_postprocess_pattern():
    # 후처리의 _DOCUMENT 끝에 있는 서류 이름 목록과 같아야 한다. 한쪽만 고치면 이 테스트가 알린다.
    names = _DOCUMENT.pattern.rsplit("(?:", 1)[1].split(")", 1)[0].split("|")

    assert sorted(DOCUMENT_NAMES) == sorted(names)


@pytest.mark.parametrize(
    "quote",
    [
        "기초생활수급자 또는 차상위계층 증명서(대상자에 한함)",
        "장애인복지카드(장애인증명서) 사본 1부",
        "보호연장 및 보호종료청년으로 관련 증빙서류 제출할 수 있는 자",
        "주민등록등본상 1년 이상 거주",
        "장학금신청서, 개인정보동의서, 통장사본",
        "소정 양식의 추천서",
        "국가유공자 또는 북한이탈주민",
        "대한민국국적을소지한자중지원대상대학의재학생",
        "직전 학기 평점 4.5 만점 기준 3.5 이상",
        "",
    ],
)
def test_document_name_check_agrees_with_the_postprocess_pattern(quote):
    assert bool(_DOCUMENT_NAME.search(quote)) == bool(_DOCUMENT.search(quote))


def test_document_name_pattern_has_nothing_to_backtrack_over():
    # 반복이나 묶음이 없는 낱말 나열이면 검색 시간이 구절 길이에 비례한다.
    assert not set("*+?{}[]()\\") & set(_DOCUMENT_NAME.pattern)


@pytest.mark.parametrize("size", [1_000, 2_000, 8_000, 20_000])
def test_long_quote_without_spaces_or_document_name_is_graded_quickly(size):
    # 리뷰의 예시: 공백도 서류 이름도 없는 긴 구절. 고치기 전에는 8,000자에 2초가 넘게 걸렸다.
    requirement = text("가" * size)

    started = time.perf_counter()
    grade = assign_priority(requirement)
    elapsed = time.perf_counter() - started

    assert grade == REQUIRED
    assert elapsed < 0.5


def test_document_name_at_the_end_of_a_long_quote_is_still_found():
    assert assign_priority(text("가" * 8_000 + "기초생활수급자증명서")) == REQUIRED
    assert assign_priority(text("가" * 8_000 + "기초생활수급자")) == CORE
