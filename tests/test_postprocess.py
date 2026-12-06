"""후처리 규칙: 규칙마다 걸리는 입력과 걸리면 안 되는 입력을 나란히 둔다. LLM·네트워크 없음."""

import pytest

from src.service.modules.document_analysis.contract_validator import validate_requirements
from src.service.modules.document_analysis.postprocess import (
    VALUE_LIST_MIN,
    Refined,
    Rule,
    refine,
    refine_group,
)
from src.service.modules.document_analysis.quotes import SourceIndex
from src.service.modules.document_analysis.schemas import Requirement, SourceLocation
from tests.source_fakes import body_source, pdf_source


def req(
    quote: str,
    field: str = "other",
    operator: str = "TEXT",
    expected: object = None,
    *,
    scale: object = None,
    required: bool = True,
    description: str = "조건 설명",
) -> Requirement:
    return Requirement(
        field=field,
        operator=operator,
        expected_value=expected,
        gpa_scale=scale,
        required=required,
        description=description,
        source_quote=quote,
        source_location=None,
    )


def run(requirement: Requirement, source_text: str | None = None) -> Refined:
    index = SourceIndex(body_source(source_text or requirement.source_quote))
    return refine(requirement, index)


# 자격 조건이 아니라서 빠지는 문장
DROPPED = [
    pytest.param(req("재학증명서 1부 제출"), Rule.PROCEDURE, id="제출 서류"),
    pytest.param(req("신청서에 서명 날인 후 제출하여야 합니다."), Rule.PROCEDURE, id="서명·날인"),
    pytest.param(req("최근 1개월 발급분 제출"), Rule.PROCEDURE, id="발급 기준"),
    pytest.param(req("제출 서류: 성적증명서 1부"), Rule.PROCEDURE, id="제출 서류 제목"),
    pytest.param(req("서류 심사 후 면접 실시"), Rule.PROCEDURE, id="면접"),
    pytest.param(req("학과장 추천서 제출"), Rule.PROCEDURE, id="추천서 제출은 서류"),
    pytest.param(req("선발 결과는 개별 통보 예정"), Rule.PROCEDURE, id="선발 결과 안내"),
    pytest.param(req("장학금은 학기당 1회 지급"), Rule.PROCEDURE, id="지급 횟수"),
    pytest.param(req("근로 중 개인 용무 금지"), Rule.PROCEDURE, id="근로 수칙"),
    pytest.param(req("주 20시간 이내 근로"), Rule.WORK_HOURS, id="근로 시간 운영"),
    pytest.param(
        req("주 18시간 근로", "volunteerHours", "GTE", 18),
        Rule.WORK_HOURS,
        id="근로 시간이 봉사 시간으로 뽑힘",
    ),
    pytest.param(req("성별: 남 또는 여", "gender"), Rule.GENDER_ALL, id="남 또는 여"),
    pytest.param(
        req("남녀 모두", "gender", "IN", ["MALE", "FEMALE"]), Rule.GENDER_ALL, id="두 성별 IN"
    ),
]

# 아무 규칙도 걸리지 않고 그대로 남는 조건
UNCHANGED = [
    pytest.param(req("학과장이 추천한 자"), id="추천이 자격"),
    pytest.param(
        req("성적증명서상 평점 3.0 이상", "cumulativeGpa", "GTE", 3.0),
        id="서류 이름이 든 학점 조건",
    ),
    pytest.param(req("직전학기 12학점 이상 이수 및 성적증명서 제출"), id="자격과 서류가 섞인 TEXT"),
    pytest.param(req("한국장학재단 국가장학금 신청 필수"), id="국가장학금 신청"),
    pytest.param(req("타 장학금 중복 수혜 금지"), id="중복 수혜"),
    pytest.param(req("주 18시간 이상 근로 가능한 자"), id="사람을 가리키는 근로 시간"),
    pytest.param(req("평가점수 80점 이상"), id="평가점수의 가점은 우대가 아님"),
    pytest.param(req("여학생", "gender", "EQ", "FEMALE"), id="여학생"),
    pytest.param(req("봉사시간 20시간 이상", "volunteerHours", "GTE", 20), id="봉사 시간"),
    pytest.param(req("재학생", "enrollmentStatus", "EQ", "ENROLLED"), id="재학생"),
    pytest.param(
        req(
            "재학생(휴학생 제외)",
            "enrollmentStatus",
            "EQ",
            "ENROLLED",
            description="재학생. 휴학생은 지원할 수 없다",
        ),
        id="제외가 다른 절에 붙음",
    ),
    pytest.param(
        req(
            "2학년 이상(편입생 제외)",
            "grade",
            "GTE",
            2,
            description="2학년 이상. 편입생은 지원할 수 없다",
        ),
        id="학년 조건과 다른 절의 제외",
    ),
    pytest.param(req("간호학과", "department", "EQ", "간호학과"), id="학과"),
    pytest.param(
        req("2026년 2학기 1·2구간", "incomeBracket", "IN", [1, 2]), id="구간 나열은 범위가 아님"
    ),
    pytest.param(req("학자금 지원구간 8구간 이하", "incomeBracket", "LTE", 8), id="구간 이하"),
    pytest.param(req("2·4학년", "grade", "IN", [2, 4]), id="두 학년 나열"),
    pytest.param(req("2~4학년", "grade", "IN", [2, 3, 4]), id="이미 채워진 학년 범위"),
    pytest.param(req("3~4학년", "grade", "IN", [3, 4]), id="사이 값이 없는 범위"),
    pytest.param(req("저소득층 우대", required=False, description="저소득층 우대"), id="이미 우대"),
    pytest.param(req("차상위계층", "incomeBracket"), id="원문에 단독으로 있는 차상위"),
]

# 자동 판정되는 값 조건이 TEXT로 낮아진다. required는 그대로다.
DOWNGRADED = [
    pytest.param(
        req("휴학생은 복학 후 재학증명서 제출 필수", "enrollmentStatus", "EQ", "ON_LEAVE"),
        Rule.PROCEDURE_MIXED,
        "enrollmentStatus",
        id="서류 안내가 학적 필수로 뽑힘",
    ),
    pytest.param(
        req("4학년 제외", "grade", "EQ", 4, description="4학년은 지원할 수 없다"),
        Rule.EXCLUSION,
        "grade",
        id="학년 제외",
    ),
    pytest.param(
        req("남학생 제외", "gender", "EQ", "MALE", description="남학생은 지원할 수 없다"),
        Rule.EXCLUSION,
        "gender",
        id="성별 제외",
    ),
    pytest.param(
        req(
            "휴학생 지원 불가",
            "enrollmentStatus",
            "EQ",
            "ON_LEAVE",
            description="휴학생은 지원할 수 없다",
        ),
        Rule.EXCLUSION,
        "enrollmentStatus",
        id="불가",
    ),
    pytest.param(
        req("재학 중인 장애학생", "enrollmentStatus", "EQ", "ENROLLED"),
        Rule.ENROLLMENT_QUALIFIER,
        "enrollmentStatus",
        id="재학 + 장애",
    ),
    pytest.param(
        req(
            "재학생 및 휴학생(졸업예정자 제외)",
            "enrollmentStatus",
            "IN",
            ["ENROLLED", "ON_LEAVE"],
            description="재학생과 휴학생. 졸업예정자는 지원할 수 없다",
        ),
        Rule.ENROLLMENT_QUALIFIER,
        "enrollmentStatus",
        id="졸업예정자는 재학생에 포함되므로 값만으로는 통과함",
    ),
    pytest.param(
        req("특성화고 재학생", "enrollmentStatus", "EQ", "ENROLLED"),
        Rule.ENROLLMENT_QUALIFIER,
        "enrollmentStatus",
        id="특성화고",
    ),
    pytest.param(
        req("방송·통신·사이버대학 재학생", "enrollmentStatus", "EQ", "ENROLLED"),
        Rule.ENROLLMENT_QUALIFIER,
        "enrollmentStatus",
        id="방송·통신·사이버대학",
    ),
    pytest.param(
        req("기악과만 선발", "department", "EQ", "기악과"),
        Rule.DEPARTMENT_ONLY,
        "department",
        id="학과만 선발",
    ),
    pytest.param(
        req("0~9구간", "incomeBracket", "IN", [0, 9]),
        Rule.INCOME_RANGE,
        "incomeBracket",
        id="소득 범위 IN",
    ),
    pytest.param(
        req("학자금 지원구간 0~9구간", "incomeBracket", "LTE", 9),
        Rule.INCOME_RANGE,
        "incomeBracket",
        id="소득 범위 LTE",
    ),
    pytest.param(
        req("소득 3구간 이하 우대", "incomeBracket", "LTE", 3, description="소득 3구간 이하"),
        Rule.PREFERENCE_MIXED,
        "incomeBracket",
        id="우대 표지가 인용문에만 있는 값 조건",
    ),
    pytest.param(
        req("교육 40시간 이상 이수", "volunteerHours", "GTE", 40),
        Rule.NOT_VOLUNTEER,
        "other",
        id="봉사가 아닌 시간",
    ),
]

# 필수 → 우대
OPTIONAL = [
    pytest.param(
        req(
            "차상위계층",
            "incomeBracket",
            description="차상위계층에게 우대 가산점을 부여한다",
        ),
        "incomeBracket",
        id="설명에 우대 가산점",
    ),
    pytest.param(req("다자녀 가정 우선 선발"), "other", id="인용문에 우선 선발"),
    pytest.param(req("차상위계층 : 3점 가점"), "other", id="가점"),
    pytest.param(
        req(
            "소득 3구간 이하 우대",
            "incomeBracket",
            "LTE",
            3,
            description="소득 3구간 이하는 우대한다",
        ),
        "incomeBracket",
        id="값 조건으로 뽑힌 우대",
    ),
]


@pytest.mark.parametrize(("requirement", "rule"), DROPPED)
def test_non_qualification_sentence_is_dropped(requirement, rule):
    assert run(requirement) == Refined(None, (rule,))


@pytest.mark.parametrize("requirement", UNCHANGED)
def test_real_qualification_is_left_unchanged(requirement):
    assert run(requirement) == Refined(requirement, ())


@pytest.mark.parametrize(("requirement", "rule", "field"), DOWNGRADED)
def test_value_condition_is_downgraded_to_text_and_stays_required(requirement, rule, field):
    refined = run(requirement)

    assert refined.rules == (rule,)
    assert refined.requirement == requirement.model_copy(
        update={"field": field, "operator": "TEXT", "expected_value": None, "gpa_scale": None}
    )
    assert refined.requirement.required is True


@pytest.mark.parametrize(("requirement", "field"), OPTIONAL)
def test_preference_item_becomes_optional_text(requirement, field):
    refined = run(requirement)

    assert refined.rules == (Rule.PREFERENCE,)
    assert refined.requirement == requirement.model_copy(
        update={
            "field": field,
            "operator": "TEXT",
            "expected_value": None,
            "gpa_scale": None,
            "required": False,
        }
    )


def test_gpa_scale_is_cleared_when_a_gpa_condition_is_downgraded():
    requirement = req(
        "직전 학기 평점 4.5 만점 기준 3.5 이상(편입생 제외)",
        "previousSemesterGpa",
        "GTE",
        3.5,
        scale=4.5,
        description="직전 학기 평점 3.5 이상. 편입생은 지원할 수 없다",
    )

    refined = run(requirement)

    assert refined.rules == (Rule.EXCLUSION,)
    assert refined.requirement.operator == "TEXT"
    assert refined.requirement.expected_value is None
    assert refined.requirement.gpa_scale is None


@pytest.mark.parametrize(
    "quote",
    ["국가근로 참여 중인 재학생은 선발 제외", "방송·통신·사이버대학 재학생 제외"],
)
def test_exclusion_emitted_as_enrolled_is_downgraded_and_its_description_is_replaced(quote):
    # 12/6 학생 화면: 제외 문장이 EQ ENROLLED로 나가 재학생이 "통과"했다.
    # 설명도 "…재학생이어야 한다"로 뒤집혀 있었다.
    requirement = req(quote, "enrollmentStatus", "EQ", "ENROLLED", description="재학생이어야 한다")

    refined = run(requirement)

    assert refined.rules == (Rule.EXCLUSION, Rule.EXCLUSION_DESCRIPTION)
    assert refined.requirement.operator == "TEXT"
    assert refined.requirement.expected_value is None
    assert refined.requirement.required is True
    assert refined.requirement.description == quote


def test_text_exclusion_with_a_positive_description_gets_the_quote_as_description():
    requirement = req("휴학생 제외", "enrollmentStatus", description="휴학생이어야 한다")

    refined = run(requirement)

    assert refined.rules == (Rule.EXCLUSION_DESCRIPTION,)
    assert refined.requirement == requirement.model_copy(update={"description": "휴학생 제외"})


@pytest.mark.parametrize("quote", ["2~4학년", "2학년~4학년", "2 ~ 4학년", "2-4학년"])
def test_grade_range_written_as_two_ends_is_filled(quote):
    requirement = req(quote, "grade", "IN", [2, 4])

    refined = run(requirement)

    assert refined.rules == (Rule.GRADE_RANGE,)
    assert refined.requirement == requirement.model_copy(update={"expected_value": [2, 3, 4]})


@pytest.mark.parametrize(
    ("source_text", "quote", "expected_quote"),
    [
        pytest.param(
            "지원 대상: 기초생활수급자 및 차상위계층 가정의 대학생",
            "차상위계층",
            "기초생활수급자 및 차상위계층",
            id="및",
        ),
        pytest.param(
            "기초생활수급자, 차상위계층, 한부모가족 중 해당자",
            "기초생활수급자",
            "기초생활수급자, 차상위계층, 한부모가족",
            id="쉼표 나열",
        ),
        pytest.param("기초·차상위 가정", "차상위", "기초·차상위", id="가운데점"),
        pytest.param(
            "기초생활수급자 또는\n차상위계층",
            "차상위계층",
            "기초생활수급자 또는 차상위계층",
            id="줄바꿈",
        ),
    ],
)
def test_one_item_of_a_special_eligibility_list_is_merged_into_the_whole_list(
    source_text, quote, expected_quote
):
    # 수급·차상위 한 낱말만 필수로 나가면 Backend가 자동 판정해 다른 쪽 학생이 부적격이 된다.
    requirement = req(quote, "incomeBracket", description="차상위계층이어야 한다")

    refined = run(requirement, source_text)

    assert refined.rules == (Rule.SPECIAL_LIST,)
    assert refined.requirement == Requirement(
        field="other",
        operator="TEXT",
        expected_value=None,
        gpa_scale=None,
        required=True,
        description=f"다음 중 하나에 해당: {expected_quote}",
        source_quote=expected_quote,
        source_location=None,
    )


def test_merged_special_list_gets_the_location_of_the_list():
    index = SourceIndex(pdf_source("3001", ["장학생 선발 공고", "기초생활수급자 및 차상위계층"]))
    requirement = req("차상위계층", "incomeBracket").model_copy(
        update={"source_location": SourceLocation(document_id="3001", page=2, section=None)}
    )

    refined = refine(requirement, index)

    assert refined.requirement.source_quote == "기초생활수급자 및 차상위계층"
    assert refined.requirement.source_location == SourceLocation(
        document_id="3001", page=2, section=None
    )


def test_optional_special_eligibility_item_is_not_merged():
    requirement = req("차상위계층", "incomeBracket", required=False)

    assert run(requirement, "기초생활수급자 및 차상위계층 우대") == Refined(requirement, ())


def _all_cases() -> list[Requirement]:
    groups = (DROPPED, UNCHANGED, DOWNGRADED, OPTIONAL)
    return [param.values[0] for group in groups for param in group]


@pytest.mark.parametrize("requirement", _all_cases())
def test_every_refined_requirement_passes_the_backend_contract(requirement):
    refined = run(requirement)

    if refined.requirement is not None:
        result = validate_requirements([refined.requirement], True, set())
        assert result.rejected == []


@pytest.mark.parametrize("requirement", _all_cases())
def test_refine_does_not_change_its_input(requirement):
    before = requirement.model_copy(deep=True)

    run(requirement)

    assert requirement == before


# ---- 공고 단위 규칙(refine_group): 조건 여러 개를 함께 본다


def located(requirement: Requirement, document_id: str | None) -> Requirement:
    if document_id is None:
        return requirement
    location = SourceLocation(document_id=document_id, page=None, section=None)
    return requirement.model_copy(update={"source_location": location})


def address(value: str, document_id: str | None = None, *, required: bool = True) -> Requirement:
    return located(req(value, "residenceAddress", "EQ", value, required=required), document_id)


COUNTRIES = ["가나", "네팔", "라오스", "몽골", "베트남", "케냐"]


def test_two_required_eq_conditions_with_different_values_become_text():
    # 12/6 60건: 필수 조건은 AND로 묶여서, 값이 다른 EQ 둘은 아무도 함께 통과할 수 없다.
    grade = req("3학년 이상", "grade", "GTE", 3)
    first, second = address("경주시"), address("포항시")

    refined = refine_group([first, grade, second])

    assert refined.applied == (Rule.CONFLICTING_VALUES, None, Rule.CONFLICTING_VALUES)
    assert refined.requirements == [
        first.model_copy(update={"operator": "TEXT", "expected_value": None}),
        grade,
        second.model_copy(update={"operator": "TEXT", "expected_value": None}),
    ]
    assert all(requirement.required for requirement in refined.requirements)


@pytest.mark.parametrize(
    "requirements",
    [
        pytest.param([address("경주시")], id="값 조건 하나"),
        pytest.param(
            [address("경주시"), req("경주시 거주자", "residenceAddress", "EQ", "경주시")],
            id="인용문만 다른 같은 값",
        ),
        pytest.param([address("경주시"), address("포항시", required=False)], id="하나는 우대"),
        pytest.param(
            [
                req("경주시·포항시", "residenceAddress", "IN", ["경주시", "포항시"]),
                req("울산광역시", "residenceAddress", "IN", ["울산광역시"]),
            ],
            id="IN은 이 규칙의 대상이 아님",
        ),
        pytest.param(
            [req("1구간", "incomeBracket", "EQ", 1), req("2구간", "incomeBracket", "EQ", 2)],
            id="대상 field가 아님",
        ),
        pytest.param(
            [address("경주시"), req("3학년", "grade", "EQ", 3)], id="field가 다르면 따로 본다"
        ),
        pytest.param([], id="조건 없음"),
    ],
)
def test_group_rule_leaves_conditions_that_do_not_conflict(requirements):
    refined = refine_group(requirements)

    assert refined.requirements == requirements
    assert refined.applied == (None,) * len(requirements)


def test_long_value_list_from_one_source_is_merged_into_one_text_condition():
    # 12/6 검증 실행: 첨부의 국가 목록 141개가 residenceAddress EQ 필수 조건 141개로 뽑혔다.
    grade = req("3학년 이상", "grade", "GTE", 3)
    countries = [address(name, "75") for name in COUNTRIES]

    refined = refine_group([grade, *countries])

    assert refined.applied == (None, *[Rule.VALUE_LIST] * len(COUNTRIES))
    assert refined.requirements[0] == grade
    (merged,) = refined.requirements[1:]
    assert (merged.field, merged.operator, merged.expected_value) == (
        "residenceAddress",
        "TEXT",
        None,
    )
    assert merged.required is True
    # 인용문은 원문에 있어야 하므로 지어내지 않고 첫 항목의 것을 쓴다.
    assert merged.source_quote == "가나"
    assert merged.source_location == countries[0].source_location
    assert f"{len(COUNTRIES)}개 항목" in merged.description


def test_value_list_threshold_counts_different_values_in_one_source():
    below = [address(name, "75") for name in COUNTRIES[: VALUE_LIST_MIN - 1]]
    repeated = [*below, address(COUNTRIES[0], "75")]

    for requirements in (below, repeated):
        refined = refine_group(requirements)
        assert set(refined.applied) == {Rule.CONFLICTING_VALUES}
        assert len(refined.requirements) == len(requirements)
        assert {requirement.operator for requirement in refined.requirements} == {"TEXT"}


def test_values_are_merged_per_source_and_the_rest_is_downgraded():
    in_body = address("경주시")
    in_attachment = [address(name, "75") for name in COUNTRIES]

    refined = refine_group([in_body, *in_attachment])

    assert refined.applied == (Rule.CONFLICTING_VALUES, *[Rule.VALUE_LIST] * len(COUNTRIES))
    assert [requirement.source_quote for requirement in refined.requirements] == ["경주시", "가나"]
    assert {requirement.operator for requirement in refined.requirements} == {"TEXT"}


def test_group_rule_result_passes_the_backend_contract_and_keeps_its_input():
    requirements = [address("경주시"), *[address(name, "75") for name in COUNTRIES]]
    before = [requirement.model_copy(deep=True) for requirement in requirements]

    refined = refine_group(requirements)

    assert requirements == before
    assert validate_requirements(refined.requirements, True, {"75"}).rejected == []
