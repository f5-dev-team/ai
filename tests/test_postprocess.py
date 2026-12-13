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
from src.service.modules.document_analysis.schemas import Requirement, SourceLocation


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


def run(requirement: Requirement) -> Refined:
    return refine(requirement)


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
    pytest.param(req("1일 최대 8시간 근로 가능"), Rule.WORK_HOURS, id="1일 최대"),
    pytest.param(req("학기 중 주 20시간까지 근로 가능"), Rule.WORK_HOURS, id="시간까지"),
    pytest.param(req("월 80시간 근로 가능"), Rule.WORK_HOURS, id="월 80시간"),
    pytest.param(req("근로 시간: 월 80시간"), Rule.WORK_HOURS, id="근로 시간 항목"),
    pytest.param(req("재학증명서를 제출하여야 합니다"), Rule.PROCEDURE, id="제출 지시"),
    pytest.param(req("외국인등록증 사본 제출"), Rule.PROCEDURE, id="서류 이름의 외국인"),
    pytest.param(req("외국인 등록증 사본 1부 제출"), Rule.PROCEDURE, id="띄어 쓴 서류 이름"),
    pytest.param(req("온라인으로만 신청 가능"), Rule.PROCEDURE, id="신청 방법 한정"),
    pytest.param(req("홈페이지에서만 신청 가능"), Rule.PROCEDURE, id="신청 장소 한정"),
    pytest.param(req("12월 12일까지만 신청 가능"), Rule.PROCEDURE, id="신청 기한 한정"),
    pytest.param(
        req("주 18시간 근로", "volunteerHours", "GTE", 18),
        Rule.WORK_HOURS,
        id="근로 시간이 봉사 시간으로 뽑힘",
    ),
    pytest.param(req("성별: 남 또는 여", "gender"), Rule.GENDER_ALL, id="남 또는 여"),
    pytest.param(
        req("남녀 모두", "gender", "IN", ["MALE", "FEMALE"]), Rule.GENDER_ALL, id="두 성별 IN"
    ),
    # 12/13 운영: 지원서 양식의 칸과 연도 괄호가 필수 TEXT 조건으로 저장됐다(31번).
    pytest.param(req("(2027년 기준)", "grade"), Rule.PERIOD_ONLY, id="연도 기준 괄호"),
    pytest.param(
        req("(2026년 2학기)", "previousSemesterGpa"), Rule.PERIOD_ONLY, id="연도 학기 괄호"
    ),
    pytest.param(
        req("2026년 2학기 기준", "incomeBracket"), Rule.PERIOD_ONLY, id="괄호 없는 연도 학기"
    ),
    pytest.param(req("2026학년도 1학기"), Rule.PERIOD_ONLY, id="학년도 학기"),
    pytest.param(req("성 별", "gender"), Rule.FORM_LABEL, id="글자 사이를 벌린 칸 이름"),
    pytest.param(req("학 년", "grade"), Rule.FORM_LABEL, id="학 년"),
    pytest.param(req("성 적", "previousSemesterGpa"), Rule.FORM_LABEL, id="성 적"),
    pytest.param(
        req("소득 분위 (2026년 2학기)", "incomeBracket"),
        Rule.FORM_LABEL,
        id="칸 이름과 연도 학기 괄호",
    ),
    pytest.param(req("학 년 (2027년 기준)", "grade"), Rule.FORM_LABEL, id="칸 이름과 연도 기준"),
    # 12/13 운영·저장 결과: 아무도 걸러내지 않는 학과·학년 조건(30·42·76번)
    pytest.param(req("(전공 무관)", "department"), Rule.NO_RESTRICTION, id="괄호 전공 무관"),
    pytest.param(req("전공 불문", "department"), Rule.NO_RESTRICTION, id="전공 불문"),
    pytest.param(req("전공 제한 없음", "department"), Rule.NO_RESTRICTION, id="전공 제한 없음"),
    pytest.param(req("학과 무관", "department"), Rule.NO_RESTRICTION, id="학과 무관"),
    pytest.param(req("학년 무관", "grade"), Rule.NO_RESTRICTION, id="학년 무관"),
    pytest.param(req("전 학년", "grade"), Rule.NO_RESTRICTION, id="전 학년"),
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
    # PR #15 리뷰: 끝말이 "자"가 아니어도 지원자가 일할 수 있는 시간은 자격이다.
    pytest.param(req("주 18시간 이상 근로 가능"), id="끝말 없는 근로 가능 시간"),
    pytest.param(req("주 18시간 근로 가능"), id="이상이 없는 근로 가능 시간"),
    pytest.param(req("월 40시간 이상 근무할 수 있어야 함"), id="근무할 수 있어야 함"),
    pytest.param(req("주 20시간 이내 근로 가능한 자"), id="상한이 있어도 사람을 가리킴"),
    pytest.param(
        req(
            "주 18시간 이상 근로 배정 가능자 우대",
            required=False,
            description="주 18시간 이상 근로 배정이 가능하면 우대한다",
        ),
        id="우대로 끝나는 근로 가능 시간",
    ),
    # PR #15 리뷰: 국적과 "…만 신청·지원 가능"은 절차로 끝나도 자격이다.
    pytest.param(req("대한민국 국적자만 신청 가능"), id="국적자만 신청 가능"),
    pytest.param(req("대한민국 국적 소지자에 한하여 신청"), id="국적"),
    pytest.param(req("내국인만 지원 가능"), id="내국인"),
    pytest.param(req("외국인 유학생 신청 가능"), id="외국인"),
    pytest.param(req("공과대학 소속만 신청 가능"), id="…만 신청 가능"),
    pytest.param(req("본인만 지원할 수 있음"), id="…만 지원할 수"),
    # 12/6 검증 실행: "신청 가능"으로 끝나는 필수 제외 조건이 절차 문장으로 빠졌다.
    pytest.param(
        req(
            "국가우수장학금(이공계) 영구탈락자. 다만, 자퇴·포기 등으로 영구 탈락한 자가 "
            "동일 대학에 신입학하거나, 타 대학으로 신·편입학한 경우에는 신청 가능",
            description=(
                "국가우수장학금(이공계) 영구탈락자는 원칙적으로 제외되지만, 자퇴·포기 등으로 "
                "영구 탈락한 사람이 동일 대학에 신입학하거나 타 대학으로 신·편입학한 경우에는 "
                "신청할 수 있다"
            ),
        ),
        id="영구탈락자 예외",
    ),
    pytest.param(req("중도 탈락자는 다음 학기부터 신청 가능"), id="탈락"),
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
    pytest.param(req("2학년 또는 3학년", "grade", "IN", [2, 3]), id="또는이 인용문 가운데에 있음"),
    pytest.param(req("일반대 3학년 이상 또는"), id="TEXT 조건은 또는으로 끝나도 그대로"),
    pytest.param(
        req("2026년 2학기 1·2구간", "incomeBracket", "IN", [1, 2]), id="구간 나열은 범위가 아님"
    ),
    pytest.param(req("학자금 지원구간 8구간 이하", "incomeBracket", "LTE", 8), id="구간 이하"),
    pytest.param(req("2·4학년", "grade", "IN", [2, 4]), id="두 학년 나열"),
    pytest.param(req("2~4학년", "grade", "IN", [2, 3, 4]), id="이미 채워진 학년 범위"),
    pytest.param(req("3~4학년", "grade", "IN", [3, 4]), id="사이 값이 없는 범위"),
    pytest.param(req("저소득층 우대", required=False, description="저소득층 우대"), id="이미 우대"),
    # 수급·차상위 한 낱말만 뽑힌 조건을 나열과 합치는 규칙은 두지 않는다(PR #15 리뷰).
    pytest.param(req("차상위계층", "incomeBracket"), id="차상위 한 낱말"),
    pytest.param(req("기초생활수급자", "incomeBracket"), id="수급 한 낱말"),
    pytest.param(req("차상위", "other"), id="other로 뽑힌 차상위"),
    pytest.param(req("기초생활수급자 및 차상위계층"), id="모델이 나열 전체를 인용"),
    # 조각 규칙(no_restriction, period_only, form_label)은 인용문 전체가 그 모양일 때만 뺀다.
    pytest.param(
        req("대한민국 국적의대학 재학생·휴학생·졸업예정자 및 졸업생 (전공 무관)", "department"),
        id="전공 무관이 든 학과 구절 전체",
    ),
    pytest.param(
        req(
            "대한민국 국적의 대학 재학생·휴학생·졸업예정자 및 졸업생(전공 무관)", "enrollmentStatus"
        ),
        id="내용이 있는 학적 인용문",
    ),
    pytest.param(req("4년제 대학교 학부 2, 3학년(전공 제한 없음)", "department"), id="학부 단서"),
    pytest.param(req("전공 무관", "enrollmentStatus"), id="학과·학년이 아닌 field의 무관"),
    pytest.param(req("전 학년", "grade", "IN", [1, 2, 3, 4]), id="값 조건 전 학년"),
    pytest.param(req("3학년", "grade", "EQ", 3), id="학년 값 조건"),
    pytest.param(req("3학년", "grade"), id="학년 TEXT는 연도가 아님"),
    pytest.param(req("4학기"), id="학기 수는 1·2학기만 연도 조각"),
    pytest.param(req("2027년 기준 2~3학년", "grade"), id="연도 기준 뒤에 학년"),
    pytest.param(req("2026학년도 2학기 성적기준"), id="연도 뒤에 성적기준"),
    pytest.param(req("성적 3.0 이상", "previousSemesterGpa"), id="칸 이름 뒤에 기준 점수"),
    pytest.param(req("학과 3학년 재학생", "department"), id="칸 이름으로 시작하는 구절"),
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
    pytest.param(
        req("주 18시간 이상 근로 가능", "volunteerHours", "GTE", 18),
        Rule.NOT_VOLUNTEER,
        "other",
        id="근로 가능 시간이 봉사 시간으로 뽑힘",
    ),
    pytest.param(
        req("전문대 1학년 2학기 이상(편입생 포함) 또는", "grade", "GTE", 1),
        Rule.TRAILING_OR,
        "grade",
        id="인용문이 또는으로 끝남",
    ),
    pytest.param(
        req("직전 학기 평점 3.0 이상 혹은,", "previousSemesterGpa", "GTE", 3.0, scale=4.5),
        Rule.TRAILING_OR,
        "previousSemesterGpa",
        id="혹은 뒤에 쉼표",
    ),
    pytest.param(
        req("(소득 3구간 이하이거나)", "incomeBracket", "LTE", 3),
        Rule.TRAILING_OR,
        "incomeBracket",
        id="거나 뒤에 닫는 괄호",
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


_FRAGMENT_RULES = {Rule.NO_RESTRICTION, Rule.PERIOD_ONLY, Rule.FORM_LABEL}


def test_no_restriction_with_its_own_exception_is_not_dropped():
    # 단서가 붙은 "전공 무관"은 실제로 학과를 가른다. 다른 규칙(제외 설명)은 걸려도 남는다.
    requirement = req("전공 무관(단, 의예과 제외)", "department")

    refined = run(requirement)

    assert refined.requirement is not None
    assert _FRAGMENT_RULES.isdisjoint(refined.rules)


@pytest.mark.parametrize(
    "requirement",
    [
        pytest.param(req("(2026년 2학기)", "incomeBracket", "LTE", 8), id="연도 괄호 값 조건"),
        pytest.param(req("성 별", "gender", "EQ", "FEMALE"), id="칸 이름 값 조건"),
        pytest.param(req("전공 무관", "department", "EQ", "간호학과"), id="무관 인용 값 조건"),
    ],
)
def test_fragment_rules_never_drop_a_value_condition(requirement):
    # 값이 있으면 Backend가 그 값으로 판정한다. 조각 규칙은 TEXT 조건만 본다.
    refined = run(requirement)

    assert refined.requirement is not None
    assert _FRAGMENT_RULES.isdisjoint(refined.rules)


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


def test_refine_keeps_the_quote_and_location_the_condition_came_with():
    # 후처리는 그 조건의 인용문만 본다. 원문의 다른 자리에서 구절을 가져와 인용문이나 위치를
    # 바꾸지 않는다(PR #15 리뷰: 다른 쪽의 우대 나열과 합쳐지던 문제).
    location = SourceLocation(document_id="3001", page=1, section=None)
    requirement = req("차상위계층", "incomeBracket").model_copy(
        update={"source_location": location}
    )

    refined = run(requirement)

    assert refined == Refined(requirement, ())
    assert refined.requirement.source_location == location


def test_optional_special_eligibility_item_is_left_unchanged():
    requirement = req("차상위계층", "incomeBracket", required=False)

    assert run(requirement) == Refined(requirement, ())


def test_there_is_no_rule_that_merges_special_eligibility_items():
    assert "special_list" not in {rule.value for rule in Rule}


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


# ---- 제외 제목 아래의 항목(규칙 6): 제외라는 말이 제목에만 있다

TITLE = "선발제외대상"
LEAVE = "2026-2학기 현재 휴학생, 초과학기생"


def test_item_under_an_exclusion_title_gets_the_title_in_its_description():
    # 운영 37번: 설명이 인용문 그대로라 화면에 필요한 조건처럼 보였다.
    requirement = req(LEAVE, "enrollmentStatus", description=LEAVE)

    refined = refine(requirement, exclusion_title=TITLE)

    assert refined.rules == (Rule.EXCLUSION_TITLE,)
    assert refined.requirement == requirement.model_copy(
        update={"description": "선발제외대상: 2026-2학기 현재 휴학생, 초과학기생"}
    )


@pytest.mark.parametrize("title", [None, ""])
def test_item_without_an_exclusion_title_is_left_unchanged(title):
    requirement = req(LEAVE, "enrollmentStatus", description=LEAVE)

    assert refine(requirement, exclusion_title=title) == Refined(requirement, ())


@pytest.mark.parametrize(
    "description",
    [
        "휴학생과 초과학기생은 지원할 수 없다",
        "휴학생, 초과학기생은 선발에서 제외",
        "휴학생이 아닌 학생",
    ],
)
def test_description_that_already_says_no_is_kept(description):
    requirement = req(LEAVE, "enrollmentStatus", description=description)

    assert refine(requirement, exclusion_title=TITLE) == Refined(requirement, ())


def test_quote_with_its_own_exclusion_mark_is_left_to_the_older_rule():
    # 인용문에 표지가 있으면 규칙 5가 본다. 제목까지 붙이지 않는다.
    requirement = req("군 복무 휴학생은 제외", "enrollmentStatus", description="군 복무 휴학생")

    refined = refine(requirement, exclusion_title=TITLE)

    assert refined.rules == (Rule.EXCLUSION_DESCRIPTION,)
    assert refined.requirement.description == "군 복무 휴학생은 제외"


def test_value_condition_under_an_exclusion_title_is_downgraded_to_text():
    # 60건 63번: "…에 미달하는 학생"이 LTE 값 조건으로 나와 자동 판정이 거꾸로 됐다.
    quote = "전체 학업성적 평점이 기준 학점 3.0(4.5 기준)에 미달하는 학생"
    requirement = req(
        quote, "cumulativeGpa", "LTE", 3.0, scale=4.5, description="평점 3.0 이상이어야 함"
    )

    refined = refine(requirement, exclusion_title="장학생 결격 사유")

    assert refined.rules == (Rule.EXCLUSION_TITLE,)
    assert refined.requirement == requirement.model_copy(
        update={
            "operator": "TEXT",
            "expected_value": None,
            "gpa_scale": None,
            "description": f"장학생 결격 사유: {quote}",
        }
    )


def test_value_condition_with_a_negative_description_is_still_downgraded():
    requirement = req(
        "휴학생", "enrollmentStatus", "EQ", "ON_LEAVE", description="휴학생은 지원할 수 없다"
    )

    refined = refine(requirement, exclusion_title=TITLE)

    assert refined.rules == (Rule.EXCLUSION_TITLE,)
    assert refined.requirement == requirement.model_copy(
        update={"operator": "TEXT", "expected_value": None}
    )


@pytest.mark.parametrize("required", [True, False])
def test_exclusion_title_rule_keeps_required_as_it_was(required):
    requirement = req("타 장학금 수혜 학생", required=required, description="타 장학금 수혜 학생")

    refined = refine(requirement, exclusion_title="장학생 결격 사유")

    assert refined.requirement.required is required
    assert refined.requirement.description == "장학생 결격 사유: 타 장학금 수혜 학생"


def test_sentence_that_is_not_a_qualification_is_still_dropped_under_an_exclusion_title():
    requirement = req("신청서 제출", description="신청서 제출")

    assert refine(requirement, exclusion_title=TITLE) == Refined(None, (Rule.PROCEDURE,))


EXCLUSION_TITLE_CASES = [
    req(LEAVE, "enrollmentStatus", description=LEAVE),
    req("휴학생", "enrollmentStatus", "EQ", "ON_LEAVE", description="휴학생"),
    req("3학년 이상 재학생", "grade", "GTE", 3, description="3학년 이상"),
    req("평점 3.0(4.5 기준)에 미달하는 학생", "cumulativeGpa", "LTE", 3.0, scale=4.5),
    req("기초생활수급자", "incomeBracket", description="기초생활수급자"),
    req("외국인 유학생", required=False, description="외국인 유학생"),
]


@pytest.mark.parametrize("requirement", EXCLUSION_TITLE_CASES)
def test_exclusion_title_rule_passes_the_backend_contract_and_keeps_its_input(requirement):
    before = requirement.model_copy(deep=True)

    refined = refine(requirement, exclusion_title=TITLE)

    assert requirement == before
    assert refined.requirement is not None
    assert refined.requirement.operator == "TEXT"
    assert validate_requirements([refined.requirement], True, set()).rejected == []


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
                req("포항시", "residenceAddress", "EQ", "포항시"),
            ],
            id="값이 달라도 겹치는 값이 있음(학년이 아님)",
        ),
        pytest.param(
            [
                req("8구간 이하", "incomeBracket", "LTE", 8),
                req("3구간 이하", "incomeBracket", "LTE", 3),
            ],
            id="소득 기준이 달라도 함께 만족할 수 있음",
        ),
        pytest.param(
            [
                req("평점 3.0 이상", "cumulativeGpa", "GTE", 3.0, scale=4.5),
                req("평점 3.5 이상", "cumulativeGpa", "GTE", 3.5, scale=4.5),
            ],
            id="학점 기준이 달라도 함께 만족할 수 있음",
        ),
        pytest.param(
            [req("만 39세 이하", "age", "LTE", 39), req("만 19세 이상", "age", "GTE", 19)],
            id="나이 범위",
        ),
        pytest.param(
            [req("3학년 이상", "grade", "GTE", 3), req("3학년 이상인 자", "grade", "GTE", 3)],
            id="학년 값이 같음(중복 제거에 맡긴다)",
        ),
        pytest.param(
            [req("3학년", "grade", "EQ", 3), req("3학년 재학생", "grade", "IN", [3])],
            id="EQ 3과 IN [3]은 같은 값",
        ),
        pytest.param(
            [
                req("3학년 이상", "grade", "GTE", 3),
                req("1학년 이상", "grade", "GTE", 1, required=False),
            ],
            id="학년 하나는 우대",
        ),
        pytest.param(
            [req("3학년 이상", "grade", "GTE", 3), req("전문대는 1학년 2학기 이상", "grade")],
            id="학년 하나는 이미 TEXT",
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


def lowered(requirement: Requirement) -> Requirement:
    return requirement.model_copy(
        update={"operator": "TEXT", "expected_value": None, "gpa_scale": None}
    )


# 같은 field의 필수 값 조건을 함께 만족하는 값이 없다. 모든 field, 모든 값 연산자에서 본다.
CONFLICTING = [
    pytest.param(
        # 12/12 운영 33번: 목록 제목의 "1~2학년 대상"과 본문의 "3학년 이상"이 함께 필수로 나왔다.
        [req("1~2학년 대상", "grade", "IN", [1, 2]), req("3학년 이상", "grade", "GTE", 3)],
        id="학년 IN과 GTE",
    ),
    pytest.param(
        [req("1,2학년", "grade", "IN", [1, 2]), req("3학년", "grade", "EQ", 3)],
        id="학년 IN과 EQ",
    ),
    pytest.param(
        [
            req("경주시·포항시", "residenceAddress", "IN", ["경주시", "포항시"]),
            req("울산광역시", "residenceAddress", "IN", ["울산광역시"]),
        ],
        id="겹치지 않는 IN 둘",
    ),
    pytest.param(
        [req("1구간", "incomeBracket", "EQ", 1), req("2구간", "incomeBracket", "EQ", 2)],
        id="소득 구간 EQ 둘",
    ),
    pytest.param(
        [
            req("평점 3.5 이상", "previousSemesterGpa", "GTE", 3.5, scale=4.5),
            req("평점 3.0 이하", "previousSemesterGpa", "LTE", 3.0, scale=4.5),
        ],
        id="겹치지 않는 학점 구간",
    ),
    pytest.param(
        [req("만 30세 이상", "age", "GTE", 30), req("만 19세", "age", "EQ", 19)],
        id="나이 GTE와 EQ",
    ),
    pytest.param(
        [
            req("간호학과, 물리치료학과", "department", "IN", ["간호학과", "물리치료학과"]),
            req("컴퓨터공학과", "department", "EQ", "컴퓨터공학과"),
            req("전자공학과 등", "department", "IN", ["전자공학과", "기계공학과"]),
        ],
        id="학과 목록 둘과 EQ",
    ),
]


@pytest.mark.parametrize("requirements", CONFLICTING)
def test_required_value_conditions_no_value_can_satisfy_together_become_text(requirements):
    refined = refine_group(requirements)

    assert refined.applied == (Rule.CONFLICTING_VALUES,) * len(requirements)
    # required, 인용문, 설명, 위치는 그대로다.
    assert refined.requirements == [lowered(requirement) for requirement in requirements]
    assert validate_requirements(refined.requirements, True, set()).rejected == []


# 학년 기준이 조건마다 다르다(함께 만족하는 값은 있다). 학년에서만 본다.
DIFFERENT_GRADES = [
    pytest.param(
        # 일반대 "3학년 이상"과 전문대 "1학년 2학기 이상"이 조건 둘로 나뉘었다.
        [req("3학년 이상", "grade", "GTE", 3), req("전문대 1학년 이상", "grade", "GTE", 1)],
        id="GTE 둘",
    ),
    pytest.param(
        [
            req("4년제 3~4학년", "grade", "IN", [3, 4]),
            req("6년제 3~6학년", "grade", "IN", [3, 4, 5, 6]),
        ],
        id="학제별 IN 둘",
    ),
    pytest.param(
        [req("3학년 이상", "grade", "GTE", 3), req("3학년", "grade", "EQ", 3)],
        id="GTE와 EQ",
    ),
    pytest.param(
        [req("2학년 이상", "grade", "GTE", 2), req("3학년 이하", "grade", "LTE", 3)],
        id="GTE와 LTE로 나뉜 범위도 낮춘다",
    ),
]


@pytest.mark.parametrize("requirements", DIFFERENT_GRADES)
def test_required_grade_conditions_with_different_values_become_text(requirements):
    refined = refine_group(requirements)

    assert refined.applied == (Rule.DIFFERENT_VALUES,) * len(requirements)
    assert refined.requirements == [lowered(requirement) for requirement in requirements]
    assert validate_requirements(refined.requirements, True, set()).rejected == []


def test_group_rule_lowers_every_required_value_condition_of_the_field_and_nothing_else():
    # 같은 field라도 우대 조건과 이미 TEXT인 조건은 판단에 넣지 않고 건드리지도 않는다.
    optional = req("4학년 우대", "grade", "EQ", 4, required=False)
    text = req("전문대는 1학년 2학기 이상", "grade")
    age = req("만 39세 이하", "age", "LTE", 39)
    low, same, high = (
        req("1~2학년 대상", "grade", "IN", [1, 2]),
        req("3학년 이상인 자", "grade", "GTE", 3),
        req("3학년 이상", "grade", "GTE", 3),
    )

    refined = refine_group([optional, low, text, age, same, high])

    conflict = Rule.CONFLICTING_VALUES
    assert refined.applied == (None, conflict, None, None, conflict, conflict)
    assert refined.requirements == [optional, lowered(low), text, age, lowered(same), lowered(high)]


# 값의 형식이 계약에 맞지 않는 조건. 공고 단위 규칙의 판단에서 빼고 그대로 둔다.
MALFORMED = [
    pytest.param(
        # PR #24 리뷰: 글자 경계값 때문에 정상 조건까지 TEXT가 되면 계약 검사의 거름이 사라진다.
        [req("만 30세 이상", "age", "GTE", 30), req("만 39세 이하", "age", "LTE", "39")],
        id="LTE의 값이 글자",
    ),
    pytest.param(
        [req("3학년 이상", "grade", "GTE", 3), req("3학년", "grade", "EQ", "3")],
        id="숫자 field의 EQ 값이 글자",
    ),
    pytest.param(
        [req("3학년 이상", "grade", "GTE", 3), req("1~2학년", "grade", "IN", [])],
        id="IN의 값이 빈 목록",
    ),
    pytest.param(
        [req("3학년 이상", "grade", "GTE", 3), req("1학년", "grade", "IN", 1)],
        id="IN의 값이 목록이 아님",
    ),
    pytest.param(
        [req("3학년 이상", "grade", "GTE", 3), req("1,2학년", "grade", "EQ", [1, 2])],
        id="EQ의 값이 목록",
    ),
    pytest.param(
        [req("3학년 이상", "grade", "GTE", 3), req("1학년", "grade", "EQ", None)],
        id="EQ의 값이 없음",
    ),
    pytest.param(
        [req("1,2학년", "grade", "IN", [1, "2"]), req("3학년 이상", "grade", "GTE", 3)],
        id="IN에 숫자와 글자가 섞임",
    ),
    pytest.param(
        [
            req("간호학과", "department", "EQ", "간호학과"),
            req("3학년 이상", "department", "GTE", 3),
        ],
        id="글자 field에 GTE",
    ),
    pytest.param(
        [
            req("경주시", "residenceAddress", "EQ", "경주시"),
            req("포항시", "residenceAddress", "EQ", 7),
        ],
        id="글자 field의 EQ 값이 숫자",
    ),
]


@pytest.mark.parametrize("requirements", MALFORMED)
def test_group_rule_ignores_a_condition_whose_value_breaks_the_contract(requirements):
    refined = refine_group(requirements)

    assert refined.requirements == requirements
    assert refined.applied == (None,) * len(requirements)
    # 틀린 조건은 계약 검사가 거르고 requirementsComplete를 false로 만든다(전과 같다).
    checked = validate_requirements(refined.requirements, True, set())
    assert len(checked.rejected) == 1
    assert checked.requirements_complete is False


def test_group_rule_still_judges_the_well_formed_conditions_next_to_a_malformed_one():
    low = req("1~2학년 대상", "grade", "IN", [1, 2])
    high = req("3학년 이상", "grade", "GTE", 3)
    malformed = req("4학년 이하", "grade", "LTE", "4")

    refined = refine_group([low, malformed, high])

    assert refined.applied == (Rule.CONFLICTING_VALUES, None, Rule.CONFLICTING_VALUES)
    assert refined.requirements == [lowered(low), malformed, lowered(high)]


def test_gpa_scale_is_cleared_when_the_group_rule_lowers_a_gpa_condition():
    high = req("평점 3.5 이상", "cumulativeGpa", "GTE", 3.5, scale=4.5)
    low = req("평점 3.0 이하", "cumulativeGpa", "LTE", 3.0, scale=4.5)

    refined = refine_group([high, low])

    assert [requirement.gpa_scale for requirement in refined.requirements] == [None, None]


def test_value_list_is_not_merged_when_the_values_can_be_satisfied_together():
    # 같은 값이 여러 번 나온 것은 목록이 아니다.
    requirements = [address("가나", "75") for _ in range(VALUE_LIST_MIN + 1)]

    refined = refine_group(requirements)

    assert refined.requirements == requirements


def test_long_value_list_is_not_merged_in_a_field_outside_the_list_fields():
    # 12/12 34건 5번: 소득 구간 표가 incomeBracket EQ 1~5로 뽑혔다. 낮추기만 하고 각각 남긴다.
    brackets = [
        located(req(f"{number}구간", "incomeBracket", "EQ", number), "75")
        for number in range(1, VALUE_LIST_MIN + 1)
    ]

    refined = refine_group(brackets)

    assert refined.applied == (Rule.CONFLICTING_VALUES,) * len(brackets)
    assert refined.requirements == [lowered(requirement) for requirement in brackets]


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
