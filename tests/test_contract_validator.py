"""계약 검증기가 Backend 규칙과 같은 판정을 내리는지 확인한다.

행 id 앞의 번호(A7, C3 등)는 규칙의 출처를 가리킨다.
- A: ScholarshipConditionRules.isValid, DocumentAnalysisRequirements.validate
- B: JsonConfig (계약에 없는 키 거부, 타입 자동 변환 없음)
- C: Backend 코드는 검사하지 않지만 저장이나 JSON 변환에서 실패하는 값

- D: Backend는 받지만 팀이 정한 범위를 벗어난 값(priority 1~3, 날짜는 "YYYY-MM-DD"만)
- P: DocumentAnalysisState.recordApplicationPeriod, parseApplicationDate

"(Backend ...)"가 붙은 행은 f5-dev-team/backend develop 3cbcf13 테스트의 예시를 그대로 옮긴 것이다.
D·P 행의 "(Backend ...)"는 dc8753f의 DocumentAnalysisIntegrationTest에서 옮겼다.
"""

import copy
import json
import logging
from collections.abc import Mapping
from decimal import Decimal

import pytest

from src.service.modules.document_analysis.contract_validator import (
    _LOCATION_FIELDS,
    _REQUIREMENT_FIELDS,
    FIELDS,
    MISSING_LABEL,
    NATIONALITY_VALUES,
    OPERATORS,
    PRIORITIES,
    UNLOGGABLE_LABEL,
    PeriodValidation,
    ValidationResult,
    _to_decimal,
    validate_application_period,
    validate_requirements,
)
from src.service.modules.document_analysis.schemas import Requirement, SourceLocation
from tests.contract_json import assert_same_json, load_fixture

DOCUMENT_IDS = frozenset({"3001"})
NAN = float("nan")
INF = float("inf")
# "가"는 UTF-8로 3바이트다. 21,845자가 TEXT 컬럼 한도인 65,535바이트다.
TEXT_AT_LIMIT = "가" * 21_845


def req(**changes) -> dict:
    """규칙에 맞는 조건 하나(grade GTE 3)에서 일부만 바꾼다."""
    requirement = {
        "field": "grade",
        "operator": "GTE",
        "expectedValue": 3,
        "required": True,
        "description": "3학년 이상",
    }
    requirement.update(changes)
    return requirement


def without(key: str) -> dict:
    requirement = req()
    del requirement[key]
    return requirement


def nationality(**changes) -> dict:
    """규칙에 맞는 국적 조건 하나(nationalityType EQ KOREAN)에서 일부만 바꾼다."""
    requirement = {
        "field": "nationalityType",
        "operator": "EQ",
        "expectedValue": "KOREAN",
        "required": True,
        "description": "대한민국 국적자",
    }
    requirement.update(changes)
    return requirement


def gpa(**changes) -> dict:
    """규칙에 맞는 학점 조건 하나(previousSemesterGpa GTE 3.5, 4.5 만점)에서 일부만 바꾼다."""
    requirement = {
        "field": "previousSemesterGpa",
        "operator": "GTE",
        "expectedValue": 3.5,
        "gpaScale": 4.5,
        "required": True,
        "description": "직전 학기 평점",
    }
    requirement.update(changes)
    return requirement


def located(**changes) -> dict:
    """요청에 있는 문서 3001을 가리키는 조건에서 sourceLocation 일부만 바꾼다."""
    location = {"documentId": "3001", "page": None, "section": None}
    location.update(changes)
    return req(sourceLocation=location)


def validate(items, complete: object = True, document_ids=DOCUMENT_IDS) -> ValidationResult:
    return validate_requirements(items, complete, document_ids)


def reasons(result: ValidationResult) -> list[str]:
    return [rejected.reason for rejected in result.rejected]


def dump(requirement: Requirement) -> dict:
    """응답으로 나갈 때와 같은 모양(JSON 타입, camelCase 키)으로 바꾼다."""
    return requirement.model_dump(mode="json", by_alias=True)


# ---------- 통과: 계약에 맞는 조건은 그대로 나간다 ----------

VALID = [
    pytest.param(req(required=False), id="A2 required false"),
    # 국적(Backend DocumentAnalysisIntegrationTest.storesExtractedNationalityCondition)
    pytest.param(nationality(), id="국적 EQ KOREAN"),
    pytest.param(nationality(expectedValue="FOREIGNER"), id="국적 EQ FOREIGNER"),
    pytest.param(nationality(required=False), id="국적 EQ 우대(required false)"),
    pytest.param(nationality(gpaScale=None), id="국적 EQ gpaScale null"),
    pytest.param(
        {
            "field": "other",
            "operator": "TEXT",
            "expectedValue": None,
            "description": "추천서 확인",
            "required": True,
            "sourceQuote": None,
        },
        id="A6 other TEXT null (Backend AdminScholarshipApiIntegrationTest:194)",
    ),
    pytest.param(req(operator="TEXT", expectedValue=None), id="A6 grade TEXT null"),
    pytest.param(
        {"field": "incomeBracket", "operator": "TEXT", "required": True, "description": "차상위"},
        id="A6 TEXT expectedValue 키 없음",
    ),
    pytest.param(
        {
            "field": "grade",
            "operator": "GTE",
            "expectedValue": 3,
            "description": "3학년 이상",
            "required": True,
            "sourceQuote": None,
        },
        id="A7 grade GTE 3 (Backend AdminScholarshipApiIntegrationTest:229)",
    ),
    pytest.param(
        req(expectedValue=2.0),
        id="A7 grade GTE 2.0 (Backend AdminScholarshipApiIntegrationTest:242)",
    ),
    pytest.param(req(operator="LTE", expectedValue=4), id="A7 grade LTE 4"),
    pytest.param(req(field="age", operator="LTE", expectedValue=29), id="A7 age LTE 29"),
    pytest.param(req(field="volunteerHours", expectedValue=40), id="A7 volunteerHours GTE 40"),
    pytest.param(
        req(field="incomeBracket", operator="LTE", expectedValue=4), id="A7 incomeBracket LTE 4"
    ),
    pytest.param(req(field="cumulativeGpa", expectedValue=3.5), id="A7 cumulativeGpa GTE 3.5"),
    pytest.param(req(operator="EQ", expectedValue=3), id="A8 grade EQ 3"),
    pytest.param(req(field="gender", operator="EQ", expectedValue="MALE"), id="A8 gender EQ MALE"),
    pytest.param(
        req(field="department", operator="EQ", expectedValue="컴퓨터공학과"),
        id="A8 department EQ 문자열",
    ),
    pytest.param(
        req(field="residenceAddress", operator="EQ", expectedValue="경기도"),
        id="A8 residenceAddress EQ 문자열",
    ),
    pytest.param(
        req(field="incomeBracket", operator="EQ", expectedValue=4), id="A8 incomeBracket EQ 숫자"
    ),
    pytest.param(
        req(field="incomeBracket", operator="EQ", expectedValue="4"),
        id="A8 incomeBracket EQ 숫자 문자열",
    ),
    pytest.param(req(operator="IN", expectedValue=[1, 2]), id="A9 grade IN [1,2]"),
    pytest.param(
        req(field="enrollmentStatus", operator="IN", expectedValue=["ENROLLED", "ON_LEAVE"]),
        id="A9 enrollmentStatus IN 문자열 배열",
    ),
    pytest.param(
        req(field="incomeBracket", operator="IN", expectedValue=["가", "나"]),
        id="A9 incomeBracket IN 문자열 배열",
    ),
    pytest.param(
        req(field="incomeBracket", operator="IN", expectedValue=[1, 2.5]),
        id="A9 incomeBracket IN 정수와 소수",
    ),
    pytest.param(
        load_fixture("document_analysis_result_completed.json")["requirements"][0],
        id="A10 학점 GTE 3.5 + 4.5 (Backend DocumentAnalysisIntegrationTest result())",
    ),
    pytest.param(
        {
            "field": "previousSemesterGpa",
            "operator": "IN",
            "expectedValue": [3.0, 3.5],
            "gpaScale": 4.5,
            "required": True,
            "description": "직전 학기 평점",
        },
        id="A10 학점 IN [3.0,3.5] + 4.5 (Backend DocumentAnalysisIntegrationTest:241 READY)",
    ),
    pytest.param(gpa(operator="EQ", expectedValue=4.5), id="A10 expectedValue가 gpaScale과 같음"),
    pytest.param(gpa(gpaScale=4), id="A10 gpaScale 정수 4"),
    pytest.param(gpa(gpaScale=4.3, expectedValue=3.3), id="A10 gpaScale 4.3"),
    pytest.param(gpa(gpaScale=99.99), id="A10 gpaScale 99.99"),
    pytest.param(gpa(gpaScale=0.01, expectedValue=0), id="A10 gpaScale 0.01"),
    pytest.param(gpa(field="cumulativeGpa"), id="A10 cumulativeGpa + gpaScale"),
    pytest.param(located(), id="A11 요청에 있는 documentId"),
    pytest.param(located(page=1), id="A12 page 1"),
    pytest.param(located(section="가" * 255), id="A13 section 255자"),
    pytest.param(located(section="😀" * 127 + "a"), id="A13 section 이모지 127개 + 1자 (255)"),
    pytest.param(located(section=""), id="A13 section 빈 문자열"),
    pytest.param(located(documentId=None, section="지원 자격"), id="A13 documentId 없이 section만"),
    pytest.param(req(sourceQuote=""), id="A14 sourceQuote 빈 문자열"),
    pytest.param(req(sourceQuote="   "), id="A14 sourceQuote 공백"),
    pytest.param(req(sourceLocation=None), id="A14 sourceLocation null"),
    pytest.param(
        req(sourceLocation={"documentId": None, "page": None, "section": None}),
        id="A14 sourceLocation 값이 전부 null",
    ),
    pytest.param(req(description=TEXT_AT_LIMIT), id="C3 description 65,535바이트"),
    pytest.param(req(sourceQuote=TEXT_AT_LIMIT), id="C3 sourceQuote 65,535바이트"),
    pytest.param(located(page=2**31 - 1), id="C4 page 2,147,483,647"),
    pytest.param(req(operator="EQ", expectedValue=2**63 - 1), id="C5 64비트 최댓값"),
    pytest.param(req(operator="EQ", expectedValue=-(2**63)), id="C5 64비트 최솟값"),
    pytest.param(req(priority=None), id="D priority null (Backend storesOptionalPriority null)"),
    pytest.param(req(priority=1), id="D priority 1"),
    pytest.param(req(priority=2), id="D priority 2"),
    pytest.param(
        {
            "field": "other",
            "operator": "TEXT",
            "expectedValue": None,
            "required": True,
            "description": "추천서 필요",
            "priority": 3,
        },
        id="D priority 3 (Backend storesOptionalPriorityWithTheAnalyzedVersion)",
    ),
]


@pytest.mark.parametrize("requirement", VALID)
def test_requirement_within_the_contract_is_kept_unchanged(requirement):
    result = validate([requirement])

    assert result.rejected == []
    assert result.requirements_complete is True
    assert len(result.requirements) == 1
    # 스키마를 한 번 거친 것과 타입까지 같다. 값이 보정되지 않았다.
    assert_same_json(dump(result.requirements[0]), dump(Requirement.model_validate(requirement)))


# ---------- 거부: 계약을 어긴 조건은 빠진다 ----------

INVALID = [
    # A1~A5. 필수 값과 허용 이름
    pytest.param(None, "not_an_object", id="A1 원소가 null"),
    pytest.param(req(required=None), "required", id="A2 required null"),
    pytest.param(without("required"), "required", id="A2 required 키 없음"),
    pytest.param(req(description=None), "description", id="A3 description null"),
    pytest.param(without("description"), "description", id="A3 description 키 없음"),
    pytest.param(req(description=""), "description", id="A3 description 빈 문자열"),
    pytest.param(req(description="   "), "description", id="A3 description 공백"),
    pytest.param(req(description="\n\t "), "description", id="A3 description 줄바꿈과 탭"),
    pytest.param(req(field=None), "field", id="A4 field null"),
    pytest.param(without("field"), "field", id="A4 field 키 없음"),
    pytest.param(req(field="gpa"), "field", id="A4 field 목록에 없는 이름"),
    pytest.param(req(field="departmentCode"), "field", id="A4 field Backend 프로필 이름"),
    pytest.param(req(field="Grade"), "field", id="A4 field 대소문자 다름"),
    pytest.param(req(field=""), "field", id="A4 field 빈 문자열"),
    pytest.param(req(operator=None), "operator", id="A5 operator null"),
    pytest.param(req(operator="GT"), "operator", id="A5 operator 목록에 없는 이름"),
    pytest.param(req(operator="gte"), "operator", id="A5 operator 소문자"),
    # 국적. ScholarshipConditionRules.java:22-25는 EQ + KOREAN/FOREIGNER + gpaScale null만 받는다.
    pytest.param(
        nationality(operator="TEXT", expectedValue=None),
        "operator_for_field",
        id="국적 TEXT null(다른 field와 달리 거부)",
    ),
    pytest.param(
        nationality(operator="IN", expectedValue=["KOREAN"]), "operator_for_field", id="국적 IN"
    ),
    pytest.param(
        nationality(operator="IN", expectedValue=["KOREAN", "FOREIGNER"]),
        "operator_for_field",
        id="국적 IN 두 값",
    ),
    pytest.param(nationality(operator="GTE"), "operator_for_field", id="국적 GTE"),
    pytest.param(nationality(expectedValue="한국"), "expected_value", id="국적 EQ 두 값이 아님"),
    pytest.param(nationality(expectedValue="korean"), "expected_value", id="국적 EQ 소문자"),
    pytest.param(nationality(expectedValue="KOREAN "), "expected_value", id="국적 EQ 뒤 공백"),
    pytest.param(nationality(expectedValue="OTHER"), "expected_value", id="국적 EQ OTHER"),
    pytest.param(nationality(expectedValue=None), "expected_value", id="국적 EQ null"),
    pytest.param(nationality(expectedValue=1), "expected_value", id="국적 EQ 숫자"),
    pytest.param(nationality(expectedValue=["KOREAN"]), "expected_value", id="국적 EQ 배열"),
    pytest.param(nationality(gpaScale=4.5), "gpa_scale", id="국적 EQ + gpaScale"),
    # A6. TEXT
    pytest.param(req(operator="TEXT", expectedValue="x"), "expected_value", id="A6 TEXT + 문자열"),
    pytest.param(req(operator="TEXT", expectedValue=3), "expected_value", id="A6 TEXT + 숫자"),
    pytest.param(req(operator="TEXT", expectedValue=[]), "expected_value", id="A6 TEXT + 빈 배열"),
    pytest.param(
        req(field="other", operator="TEXT", expectedValue="추천서"),
        "expected_value",
        id="A6 other TEXT + 문자열",
    ),
    # A7. GTE, LTE
    pytest.param(
        req(expectedValue="2"),
        "expected_value",
        id="A7 grade GTE 숫자 문자열 (Backend AdminScholarshipApiIntegrationTest:263 400)",
    ),
    pytest.param(req(expectedValue=None), "expected_value", id="A7 GTE null"),
    pytest.param(without("expectedValue"), "expected_value", id="A7 GTE expectedValue 키 없음"),
    pytest.param(req(expectedValue=[1]), "expected_value", id="A7 GTE 배열"),
    pytest.param(
        req(field="incomeBracket", operator="LTE", expectedValue="4"),
        "expected_value",
        id="A7 incomeBracket LTE 숫자 문자열",
    ),
    pytest.param(
        req(field="department", expectedValue=1), "operator_for_field", id="A7 department GTE"
    ),
    pytest.param(
        req(field="gender", operator="LTE", expectedValue=1),
        "operator_for_field",
        id="A7 gender LTE",
    ),
    pytest.param(req(field="other", expectedValue=1), "operator_for_field", id="A7 other GTE"),
    # A8. EQ
    pytest.param(req(operator="EQ", expectedValue="3"), "expected_value", id="A8 grade EQ 문자열"),
    pytest.param(req(operator="EQ", expectedValue=[1]), "expected_value", id="A8 grade EQ 배열"),
    pytest.param(req(operator="EQ", expectedValue=None), "expected_value", id="A8 grade EQ null"),
    pytest.param(
        req(field="gender", operator="EQ", expectedValue=1),
        "expected_value",
        id="A8 gender EQ 숫자",
    ),
    pytest.param(
        req(field="gender", operator="EQ", expectedValue=""),
        "expected_value",
        id="A8 gender EQ 빈 문자열",
    ),
    pytest.param(
        req(field="gender", operator="EQ", expectedValue=" "),
        "expected_value",
        id="A8 gender EQ 공백",
    ),
    pytest.param(
        req(field="other", operator="EQ", expectedValue="x"),
        "expected_value",
        id="A8 other EQ 문자열",
    ),
    pytest.param(
        req(field="other", operator="EQ", expectedValue=1), "expected_value", id="A8 other EQ 숫자"
    ),
    # A9. IN
    pytest.param(req(operator="IN", expectedValue=[]), "expected_value", id="A9 IN 빈 배열"),
    pytest.param(req(operator="IN", expectedValue=3), "expected_value", id="A9 IN 배열 아님"),
    pytest.param(
        req(operator="IN", expectedValue=["1"]), "expected_value", id="A9 grade IN 문자열 배열"
    ),
    pytest.param(
        req(field="gender", operator="IN", expectedValue=[1]),
        "expected_value",
        id="A9 gender IN 숫자 배열",
    ),
    pytest.param(
        req(field="incomeBracket", operator="IN", expectedValue=[1, "2"]),
        "expected_value",
        id="A9 incomeBracket IN 숫자 뒤 문자열",
    ),
    pytest.param(
        req(field="incomeBracket", operator="IN", expectedValue=["2", 1]),
        "expected_value",
        id="A9 incomeBracket IN 문자열 뒤 숫자",
    ),
    pytest.param(
        req(field="department", operator="IN", expectedValue=["a", ""]),
        "expected_value",
        id="A9 department IN 빈 문자열 포함",
    ),
    pytest.param(
        req(field="department", operator="IN", expectedValue=["a", "  "]),
        "expected_value",
        id="A9 department IN 공백 포함",
    ),
    pytest.param(
        req(field="other", operator="IN", expectedValue=["x"]), "expected_value", id="A9 other IN"
    ),
    # A10. gpaScale
    pytest.param(
        {
            "field": "previousSemesterGpa",
            "operator": "IN",
            "expectedValue": [3.0, 4.51],
            "gpaScale": 4.5,
            "required": True,
            "description": "직전 학기 평점",
        },
        "gpa_scale",
        id="A10 학점 IN [3.0,4.51] + 4.5 (Backend DocumentAnalysisIntegrationTest:241 FAILED)",
    ),
    pytest.param(gpa(expectedValue=4.6), "gpa_scale", id="A10 expectedValue가 gpaScale보다 큼"),
    pytest.param(
        gpa(operator="EQ", expectedValue=4.51), "gpa_scale", id="A10 EQ 4.51이 4.5보다 큼"
    ),
    pytest.param(req(gpaScale=4.5), "gpa_scale", id="A10 grade에 gpaScale"),
    pytest.param(
        req(field="incomeBracket", operator="EQ", expectedValue="4", gpaScale=4.5),
        "gpa_scale",
        id="A10 incomeBracket에 gpaScale",
    ),
    pytest.param(
        gpa(operator="TEXT", expectedValue=None), "gpa_scale", id="A10 학점 TEXT에 gpaScale"
    ),
    pytest.param(gpa(gpaScale=0), "gpa_scale", id="A10 gpaScale 0"),
    pytest.param(gpa(gpaScale=0.0), "gpa_scale", id="A10 gpaScale 0.0"),
    pytest.param(gpa(gpaScale=-1), "gpa_scale", id="A10 gpaScale 음수"),
    pytest.param(gpa(gpaScale=100), "gpa_scale", id="A10 gpaScale 100"),
    pytest.param(gpa(gpaScale=99.991), "gpa_scale", id="A10 gpaScale 99.991"),
    pytest.param(gpa(gpaScale=4.555), "gpa_scale", id="A10 gpaScale 소수 셋째 자리"),
    # A11~A13. sourceLocation
    pytest.param(
        located(documentId="9999"), "source_location.document_id", id="A11 요청에 없는 documentId"
    ),
    pytest.param(
        located(documentId="03001"), "source_location.document_id", id="A11 documentId 앞에 0"
    ),
    pytest.param(
        located(documentId=" 3001"), "source_location.document_id", id="A11 documentId 앞에 공백"
    ),
    pytest.param(located(documentId=""), "source_location.document_id", id="A11 documentId 빈 값"),
    pytest.param(located(page=0), "source_location.page", id="A12 page 0"),
    pytest.param(located(page=-1), "source_location.page", id="A12 page 음수"),
    pytest.param(
        located(documentId=None, page=2), "source_location.page", id="A12 documentId 없이 page"
    ),
    pytest.param(located(section="가" * 256), "source_location.section", id="A13 section 256자"),
    pytest.param(
        located(section="😀" * 128), "source_location.section", id="A13 section 이모지 128개 (256)"
    ),
    # B1. 계약에 없는 키
    pytest.param(req(confidence=0.9), "unknown_key", id="B1 조건에 모르는 키"),
    pytest.param(located(line=1), "unknown_key", id="B1 sourceLocation에 모르는 키"),
    pytest.param({**req(), 1: "x"}, "unknown_key", id="B1 문자열이 아닌 키"),
    pytest.param(req(expected_value=3), "duplicate_key", id="B1 같은 값을 두 가지 키로"),
    pytest.param(gpa(gpa_scale=4.5), "duplicate_key", id="B1 gpaScale과 gpa_scale 둘 다"),
    pytest.param(
        req(sourceLocation={"documentId": "3001", "document_id": "3001"}),
        "duplicate_key",
        id="B1 documentId와 document_id 둘 다",
    ),
    # B2. 타입 자동 변환 없음
    pytest.param("x", "not_an_object", id="B2 원소가 문자열"),
    pytest.param(3, "not_an_object", id="B2 원소가 숫자"),
    pytest.param([req()], "not_an_object", id="B2 원소가 배열"),
    pytest.param(req(field=1), "type:field", id="B2 field 숫자"),
    pytest.param(req(operator=1), "type:operator", id="B2 operator 숫자"),
    pytest.param(req(required="true"), "type:required", id="B2 required 문자열"),
    pytest.param(req(required=1), "type:required", id="B2 required 숫자"),
    pytest.param(req(description=1), "type:description", id="B2 description 숫자"),
    pytest.param(req(sourceQuote=1), "type:source_quote", id="B2 sourceQuote 숫자"),
    pytest.param(gpa(gpaScale="4.5"), "type:gpa_scale", id="B2 gpaScale 문자열"),
    pytest.param(gpa(gpaScale=True), "type:gpa_scale", id="B2 gpaScale boolean"),
    pytest.param(req(expectedValue=True), "type:expected_value", id="B2 expectedValue boolean"),
    pytest.param(
        req(operator="IN", expectedValue=[True]), "type:expected_value", id="B2 배열 안 boolean"
    ),
    pytest.param(req(expectedValue={"min": 3}), "type:expected_value", id="B2 expectedValue 객체"),
    pytest.param(
        req(operator="IN", expectedValue=[[1]]), "type:expected_value", id="B2 배열 안 배열"
    ),
    pytest.param(
        req(operator="IN", expectedValue=[1, None]), "type:expected_value", id="B2 배열 안 null"
    ),
    pytest.param(
        req(operator="IN", expectedValue=(1, 2)), "type:expected_value", id="B2 expectedValue 튜플"
    ),
    pytest.param(req(sourceLocation="3001"), "type:source_location", id="B2 sourceLocation 문자열"),
    pytest.param(
        located(documentId=3001), "type:source_location.document_id", id="B2 documentId 숫자"
    ),
    pytest.param(located(page=2.0), "type:source_location.page", id="B2 page 소수"),
    pytest.param(located(page="2"), "type:source_location.page", id="B2 page 문자열"),
    pytest.param(located(page=True), "type:source_location.page", id="B2 page boolean"),
    pytest.param(located(section=1), "type:source_location.section", id="B2 section 숫자"),
    pytest.param(req(priority="2"), "type:priority", id="B2 priority 문자열"),
    pytest.param(req(priority=2.0), "type:priority", id="B2 priority 소수"),
    pytest.param(req(priority=True), "type:priority", id="B2 priority boolean"),
    pytest.param(req(priority=[2]), "type:priority", id="B2 priority 배열"),
    # D. Backend는 받지만 팀이 정한 등급(1~3) 밖의 값
    pytest.param(req(priority=0), "priority", id="D priority 0"),
    pytest.param(req(priority=4), "priority", id="D priority 4"),
    pytest.param(req(priority=-1), "priority", id="D priority 음수"),
    pytest.param(req(priority=2**31), "priority", id="D priority Java Integer 범위 밖"),
    # C1. NaN, Infinity
    pytest.param(req(expectedValue=NAN), "non_finite_number", id="C1 expectedValue NaN"),
    pytest.param(req(expectedValue=INF), "non_finite_number", id="C1 expectedValue Infinity"),
    pytest.param(req(expectedValue=-INF), "non_finite_number", id="C1 expectedValue -Infinity"),
    pytest.param(
        req(operator="IN", expectedValue=[1.0, NAN]), "non_finite_number", id="C1 배열 안 NaN"
    ),
    pytest.param(gpa(gpaScale=NAN), "non_finite_number", id="C1 gpaScale NaN"),
    pytest.param(gpa(gpaScale=INF), "non_finite_number", id="C1 gpaScale Infinity"),
    # C2. JSON으로 내보낼 수 없는 문자열(짝 없는 서러게이트)
    pytest.param(
        req(description="조건\ud800"), "invalid_unicode:description", id="C2 description 깨진 문자"
    ),
    pytest.param(
        req(sourceQuote="\udfff"), "invalid_unicode:source_quote", id="C2 sourceQuote 깨진 문자"
    ),
    pytest.param(
        located(section="\ud800"),
        "invalid_unicode:source_location.section",
        id="C2 section 깨진 문자",
    ),
    pytest.param(
        req(field="gender", operator="EQ", expectedValue="\ud800"),
        "invalid_unicode:expected_value",
        id="C2 expectedValue 깨진 문자",
    ),
    pytest.param(
        req(field="department", operator="IN", expectedValue=["a", "\ud800"]),
        "invalid_unicode:expected_value",
        id="C2 배열 안 깨진 문자",
    ),
    # C3~C5. 저장 한도
    pytest.param(
        req(description=TEXT_AT_LIMIT + "a"),
        "too_long:description",
        id="C3 description 65,536바이트",
    ),
    pytest.param(
        req(sourceQuote=TEXT_AT_LIMIT + "a"),
        "too_long:source_quote",
        id="C3 sourceQuote 65,536바이트",
    ),
    pytest.param(located(page=2**31), "source_location.page", id="C4 page 2,147,483,648"),
    pytest.param(
        req(operator="EQ", expectedValue=2**63), "number_out_of_range", id="C5 64비트 최댓값 + 1"
    ),
    pytest.param(
        req(operator="EQ", expectedValue=-(2**63) - 1),
        "number_out_of_range",
        id="C5 64비트 최솟값 - 1",
    ),
    pytest.param(
        req(operator="IN", expectedValue=[1, 10**400]),
        "number_out_of_range",
        id="C5 배열 안 큰 정수",
    ),
]


@pytest.mark.parametrize(("item", "reason"), INVALID)
def test_requirement_outside_the_contract_is_rejected(item, reason):
    result = validate([item])

    assert result.requirements == []
    assert result.requirements_complete is False
    assert reasons(result) == [reason]
    assert result.rejected[0].index == 0


def test_document_id_is_compared_with_the_documents_of_this_request():
    # Backend DocumentAnalysisIntegrationTest:169
    # 첨부가 없는 버전에 documentId "200"을 보내면 실패한다.
    item = req(sourceLocation={"documentId": "200", "page": None, "section": None})

    assert reasons(validate([item], document_ids=set())) == ["source_location.document_id"]
    assert validate([item], document_ids={"200"}).rejected == []


# ---------- 입력의 모양: 스키마 객체와 dict ----------


def test_validated_schema_instance_passes_and_stays_equal():
    requirement = Requirement(
        field="grade", operator="GTE", expected_value=2, required=True, description="2학년 이상"
    )

    result = validate([requirement])

    assert result.rejected == []
    assert result.requirements == [requirement]


def test_snake_case_keys_are_accepted_like_the_schema():
    item = {
        "field": "previousSemesterGpa",
        "operator": "GTE",
        "expected_value": 3.5,
        "gpa_scale": 4.5,
        "required": True,
        "description": "직전 학기 평점",
        "source_quote": "직전 학기 평점 3.5 이상",
        "source_location": {"document_id": "3001", "page": 2, "section": "지원 자격"},
    }

    result = validate([item])

    assert result.rejected == []
    assert_same_json(dump(result.requirements[0]), dump(Requirement.model_validate(item)))


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"required": "yes"}, "type:required"),
        ({"expected_value": {"a": 1}}, "type:expected_value"),
        ({"expected_value": NAN}, "non_finite_number"),
        ({"description": "\ud800"}, "invalid_unicode:description"),
        ({"operator": None}, "operator"),
        ({"source_location": "3001"}, "type:source_location"),
        (
            {"source_location": SourceLocation.model_construct(document_id=3001, page=2.5)},
            "type:source_location.document_id",
        ),
        (
            {"source_location": SourceLocation.model_construct(document_id="3001", page=2.5)},
            "type:source_location.page",
        ),
    ],
    ids=[
        "required 문자열",
        "expectedValue 객체",
        "expectedValue NaN",
        "description 깨진 문자",
        "operator 없음",
        "sourceLocation 문자열",
        "documentId 숫자",
        "page 소수",
    ],
)
def test_schema_instance_built_without_validation_is_checked_again(changes, reason):
    values = {
        "field": "grade",
        "operator": "GTE",
        "expected_value": 2,
        "gpa_scale": None,
        "required": True,
        "description": "2학년 이상",
        "source_quote": None,
        "source_location": None,
    }
    values.update(changes)
    # model_construct는 검증 없이 객체를 만든다. 분석 코드가 이렇게 만든 값도 걸러야 한다.
    unvalidated = Requirement.model_construct(**values)

    assert reasons(validate([unvalidated])) == [reason]


def test_schema_instance_missing_a_required_value_is_rejected():
    assert reasons(validate([Requirement.model_construct(field="grade")])) == ["operator"]


# ---------- 맞는 조건과 틀린 조건이 섞인 결과 ----------


def test_only_valid_requirements_survive_in_order_and_complete_becomes_false():
    items = [
        req(description="첫째"),
        req(operator="GT"),
        req(field="other", operator="TEXT", expectedValue=None, description="셋째"),
        None,
        req(expectedValue="3"),
    ]

    result = validate(items, complete=True)

    assert [requirement.description for requirement in result.requirements] == ["첫째", "셋째"]
    assert result.requirements_complete is False
    assert [(r.index, r.field, r.operator, r.reason) for r in result.rejected] == [
        (1, "grade", "GT", "operator"),
        (3, UNLOGGABLE_LABEL, UNLOGGABLE_LABEL, "not_an_object"),
        (4, "grade", "GTE", "expected_value"),
    ]


@pytest.mark.parametrize(
    ("given", "expected"),
    [(True, True), (False, False), ("yes", False), (1, False), (None, False)],
)
def test_complete_is_true_only_for_exact_true_with_nothing_rejected(given, expected):
    result = validate([req()], complete=given)

    assert result.rejected == []
    assert result.requirements_complete is expected


def test_empty_requirements_keep_the_given_completeness():
    assert validate([], complete=True) == ValidationResult([], True, [])
    assert validate([], complete=False) == ValidationResult([], False, [])


# ---------- 어떤 값이 와도 예외 없이 그 원소만 뺀다 ----------


class ExplodingMapping(Mapping):
    """값을 꺼내려고 하면 예외를 던지는 dict 흉내."""

    def __getitem__(self, key):
        raise RuntimeError("값을 꺼낼 수 없음")

    def __iter__(self):
        raise RuntimeError("키를 나열할 수 없음")

    def __len__(self) -> int:
        return 1


@pytest.mark.parametrize(
    "garbage",
    [None, "x", b"x", 3, 3.5, True, [], [req()], (), object(), ExplodingMapping()],
    ids=[
        "None",
        "문자열",
        "bytes",
        "정수",
        "소수",
        "boolean",
        "빈 배열",
        "배열",
        "튜플",
        "object",
        "예외를 던지는 Mapping",
    ],
)
def test_any_garbage_element_is_rejected_without_raising(garbage):
    result = validate([req(), garbage, req()])

    assert len(result.requirements) == 2
    assert [rejected.index for rejected in result.rejected] == [1]
    assert result.requirements_complete is False


def test_unexpected_error_while_checking_rejects_only_that_element():
    assert reasons(validate([ExplodingMapping()])) == ["validator_error"]


# ---------- 순수 함수: 입력을 고치지 않고 로그를 남기지 않는다 ----------


def test_validator_does_not_change_its_input_and_does_not_log(caplog):
    items = [req(), req(operator="GT"), gpa(), located(page=2, section="지원 자격"), None]
    before = copy.deepcopy(items)

    with caplog.at_level(logging.DEBUG):
        validate(items)

    assert items == before
    assert caplog.records == []


# ---------- 뺀 조건의 기록에는 공고 본문이 없다 ----------

SECRET_FIELD = "성적이 우수한 학생-표식-2d91"
SECRET_OPERATOR = "3.5 이상-표식-77aa"
SECRET_DESCRIPTION = "설명-표식-9ab04d"
SECRET_QUOTE = "인용문-표식-51c2e8"
SECRET_KEY = "키-표식-c03f"
SECRET_VALUE = "값-표식-e5b1"


def test_rejection_record_never_carries_notice_text():
    text = {"description": SECRET_DESCRIPTION, "sourceQuote": SECRET_QUOTE}
    items = [
        req(field=SECRET_FIELD, **text),
        req(operator=SECRET_OPERATOR, **text),
        req(required="true", **text),
        req(**{SECRET_KEY: 1}, **text),
        req(field="gender", operator="EQ", expectedValue=[SECRET_VALUE], **text),
        req(sourceLocation={"documentId": SECRET_VALUE, "page": None, "section": None}, **text),
        SECRET_VALUE,
    ]

    result = validate(items)

    assert len(result.rejected) == len(items)
    record = repr(result.rejected)
    for secret in (
        SECRET_FIELD,
        SECRET_OPERATOR,
        SECRET_DESCRIPTION,
        SECRET_QUOTE,
        SECRET_KEY,
        SECRET_VALUE,
    ):
        assert secret not in record
    assert result.rejected[0].field == UNLOGGABLE_LABEL
    assert result.rejected[1].operator == UNLOGGABLE_LABEL


def test_wrong_but_name_like_field_is_kept_for_debugging():
    result = validate([req(field="gpa"), req(operator="BETWEEN"), without("field")])

    assert [(r.field, r.operator) for r in result.rejected] == [
        ("gpa", "GTE"),
        ("grade", "BETWEEN"),
        (MISSING_LABEL, "GTE"),
    ]


# ---------- Backend(Java)와 값을 같게 읽는지 ----------

# Java Character.isWhitespace()가 참인 문자 전부. String.isBlank()가 이 기준을 쓴다.
JAVA_WHITESPACE = [
    chr(code)
    for code in (
        *range(0x09, 0x0E),  # 탭, 줄바꿈, 세로 탭, 폼 피드, 캐리지 리턴
        *range(0x1C, 0x20),  # 구분 문자 4개
        0x20,
        0x1680,
        *range(0x2000, 0x2007),
        *range(0x2008, 0x200B),
        0x2028,
        0x2029,
        0x205F,
        0x3000,
    )
]
# Java는 공백으로 보지 않지만 파이썬 strip()은 공백으로 보는 문자.
# 검증기가 Backend보다 엄격한 곳이다(줄바꿈 없는 공백 3개와 NEL).
STRICTER_THAN_JAVA = [chr(code) for code in (0xA0, 0x2007, 0x202F, 0x85)]


@pytest.mark.parametrize(
    "char", JAVA_WHITESPACE + STRICTER_THAN_JAVA, ids=lambda char: f"U+{ord(char):04X}"
)
def test_text_made_only_of_whitespace_is_blank_as_in_java(char):
    assert reasons(validate([req(description=char * 2)])) == ["description"]
    assert reasons(validate([req(field="gender", operator="EQ", expectedValue=char)])) == [
        "expected_value"
    ]


@pytest.mark.parametrize("value", [4.5, 4.3, 3.0, 99.99, 4.51, 0.1 + 0.2, 1e-07, 1e16, 123456.789])
def test_decimal_used_for_gpa_comparison_equals_the_number_in_the_emitted_json(value):
    requirement = Requirement(
        field="cumulativeGpa",
        operator="GTE",
        expected_value=value,
        required=True,
        description="조건",
    )

    # Backend는 JSON 글자를 BigDecimal로 읽는다. 같은 글자를 Decimal로 읽어 비교한다.
    emitted = json.loads(requirement.model_dump_json(by_alias=True), parse_float=Decimal)

    assert emitted["expectedValue"] == _to_decimal(value)


def test_allowed_names_match_the_backend_rules():
    # ScholarshipConditionRules.java:11-14·22, CHECK ck_05_01(V1), ck_05_05(V9, 국적 추가)
    assert FIELDS == {
        "department",
        "grade",
        "enrollmentStatus",
        "cumulativeGpa",
        "previousSemesterGpa",
        "incomeBracket",
        "volunteerHours",
        "age",
        "residenceAddress",
        "gender",
        "nationalityType",
        "other",
    }
    assert NATIONALITY_VALUES == {"KOREAN", "FOREIGNER"}
    assert OPERATORS == {"GTE", "LTE", "EQ", "IN", "TEXT"}


def test_validator_knows_every_field_of_the_schema():
    # 스키마에 필드가 늘면 검증기도 함께 고쳐야 한다.
    assert set(_REQUIREMENT_FIELDS) == set(Requirement.model_fields)
    assert set(_LOCATION_FIELDS) == set(SourceLocation.model_fields)


# ---------- priority ----------


def test_priority_grades_are_one_to_three():
    assert PRIORITIES == {1, 2, 3}


def test_priority_survives_validation_for_schema_objects_and_dicts():
    as_object = Requirement(
        field="other", operator="TEXT", required=True, description="국가유공자 자녀", priority=1
    )

    result = validate([as_object, req(priority=3)])

    assert result.rejected == []
    assert [requirement.priority for requirement in result.requirements] == [1, 3]


def test_requirement_without_priority_key_is_kept_with_null_priority():
    # Backend storesOptionalPriorityWithTheAnalyzedVersion의 "omit" 경우
    result = validate([req()])

    assert result.rejected == []
    assert result.requirements[0].priority is None


def test_bad_priority_removes_only_that_requirement_and_lowers_complete():
    result = validate([req(priority=2), req(priority=7), req(priority=3)])

    assert [requirement.priority for requirement in result.requirements] == [2, 3]
    assert reasons(result) == ["priority"]
    assert result.requirements_complete is False


def test_unvalidated_schema_object_with_bad_priority_is_rejected():
    # model_construct는 검증을 건너뛴다. 검증기가 값을 다시 본다.
    broken = Requirement.model_construct(
        field="grade",
        operator="GTE",
        expected_value=3,
        gpa_scale=None,
        required=True,
        description="3학년 이상",
        source_quote=None,
        source_location=None,
        priority="1",
    )

    assert reasons(validate([broken])) == ["type:priority"]


# ---------- 신청 기간 ----------


def period(start=None, end=None, text=None) -> PeriodValidation:
    return validate_application_period(start, end, text)


def kept(start=None, end=None, text=None) -> PeriodValidation:
    return PeriodValidation(start=start, end=end, text=text, cleared=())


PERIOD_KEPT = [
    pytest.param(
        ("2026-12-01", "2026-12-10", "12월 모집"),
        id="P 시작·마감·원문 (Backend storesApplicationPeriod 1행)",
    ),
    pytest.param((None, None, "상시모집"), id="P 원문만 (Backend 3행)"),
    pytest.param((None, None, None), id="P 전부 null (Backend 4행)"),
    pytest.param((None, "2026-12-18", "~ 2026.12.18.(금) 16시 까지"), id="P 마감만"),
    pytest.param(("2026-03-02", None, "2026.3.2.부터 예산 소진 시까지"), id="P 시작만"),
    pytest.param(("2026-12-10", "2026-12-10", "12.10. 하루"), id="P 시작과 마감이 같은 날"),
    pytest.param(("2024-02-29", None, None), id="P 윤년 2월 29일"),
    pytest.param((None, None, TEXT_AT_LIMIT), id="P 원문 65,535바이트"),
]


@pytest.mark.parametrize("values", PERIOD_KEPT)
def test_period_within_the_contract_is_kept_unchanged(values):
    assert period(*values) == kept(*values)


PERIOD_CLEARED = [
    # (입력, 남는 값, 비운 이유)
    pytest.param(
        ("2026-12-10", "2026-12-01", "기간 확인"),
        (None, None, "기간 확인"),
        ("period_order",),
        id="P 시작 > 마감이면 둘 다 비움 (Backend 5행)",
    ),
    pytest.param(
        ("12.1.", "2026-12-10", "기간 안내"),
        (None, "2026-12-10", "기간 안내"),
        ("format:application_start_at",),
        id="P 날짜 모양이 아니면 그 값만 비움 (Backend 6행)",
    ),
    pytest.param(
        ("2026-12-01T09:30:00+09:00", "2026-12-10", None),
        (None, "2026-12-10", None),
        ("format:application_start_at",),
        id="D 시각이 붙은 값(Backend는 받지만 AI는 날짜만 낸다)",
    ),
    pytest.param(
        ("2026-12-01", "2026-02-30", None),
        ("2026-12-01", None, None),
        ("format:application_end_at",),
        id="P 달력에 없는 날짜",
    ),
    pytest.param(
        ("2026-12-1", "2026/12/10", None),
        (None, None, None),
        ("format:application_start_at", "format:application_end_at"),
        id="D 자릿수·구분자가 다름",
    ),
    pytest.param(
        (" 2026-12-01", "2026-12-10 ", None),
        (None, None, None),
        ("format:application_start_at", "format:application_end_at"),
        id="D 앞뒤 공백",
    ),
    pytest.param(
        ("0999-12-31", "9999-12-31", None),
        (None, None, None),
        ("format:application_start_at", "format:application_end_at"),
        id="P 연도 범위 밖",
    ),
    pytest.param(
        (20261201, "2026-12-10", None),
        (None, "2026-12-10", None),
        ("type:application_start_at",),
        id="B2 날짜 자리에 숫자",
    ),
    pytest.param(
        ("2026-12-01", True, None),
        ("2026-12-01", None, None),
        ("type:application_end_at",),
        id="B2 날짜 자리에 boolean",
    ),
    pytest.param(
        (None, None, 1),
        (None, None, None),
        ("type:application_period_text",),
        id="B2 원문 자리에 숫자",
    ),
    pytest.param(
        ("2026-12-01", "2026-12-10", "   "),
        ("2026-12-01", "2026-12-10", None),
        ("blank:application_period_text",),
        id="P 원문이 공백뿐",
    ),
    pytest.param(
        (None, None, ""),
        (None, None, None),
        ("blank:application_period_text",),
        id="P 원문이 빈 문자열",
    ),
    pytest.param(
        (None, None, TEXT_AT_LIMIT + "가"),
        (None, None, None),
        ("too_long:application_period_text",),
        id="P 원문 65,536바이트 이상",
    ),
    pytest.param(
        (None, None, "신청\ud800기간"),
        (None, None, None),
        ("invalid_unicode:application_period_text",),
        id="C2 원문에 짝 없는 서러게이트",
    ),
]


@pytest.mark.parametrize(("values", "expected", "cleared"), PERIOD_CLEARED)
def test_period_value_outside_the_contract_is_cleared_and_the_rest_kept(values, expected, cleared):
    result = period(*values)

    assert (result.start, result.end, result.text) == expected
    assert result.cleared == cleared


def test_period_reasons_never_contain_the_values():
    result = period("비밀-시작", "비밀-마감", 12345)

    assert all("비밀" not in reason and "12345" not in reason for reason in result.cleared)


@pytest.mark.parametrize("value", [object(), [], {}, b"2026-12-01", 3.5, float("nan")])
def test_period_validation_never_raises(value):
    result = period(value, value, value)

    assert (result.start, result.end, result.text) == (None, None, None)
    assert len(result.cleared) == 3
