"""Backend 계약 검증기.

분석 함수가 돌려준 조건을 Backend(f5-dev-team/backend develop dc8753f, 국적은 f02be72)와 같은
규칙으로 하나씩 검사한다. Backend는 조건이 하나라도 규칙을 어기면 응답 전체를 버리고 그 공고를
다시 분석하지 않는다. 여기서는 어긴 조건만 빼고 requirementsComplete를 false로 낮춘다.

신청 기간(validate_application_period)은 응답에 하나뿐이라 조건처럼 빼지 않는다. 어긴 값만
null로 비우고 requirementsComplete는 건드리지 않는다. Backend도 형식이 틀린 날짜를 null로
저장한다(DocumentAnalysisState.recordApplicationPeriod).

규칙의 출처
- A: ScholarshipConditionRules.isValid, DocumentAnalysisRequirements.validate
- B: JsonConfig (계약에 없는 키 거부, 타입 자동 변환 없음)
- C: Backend 코드는 검사하지 않지만 저장이나 JSON 변환에서 실패하는 값
- D: Backend는 받지만 팀이 정한 범위를 벗어난 값(priority 1~3, 날짜는 "YYYY-MM-DD"만)
- P: DocumentAnalysisState.recordApplicationPeriod, parseApplicationDate

이 모듈은 로그를 남기지 않고, 입력을 고치지 않고, 값을 보정하지 않는다("2"를 2로 바꾸지 않는다).
뺀 조건의 기록에는 field, operator, 이유만 담는다. 공고 본문과 인용문은 담지 않는다.
"""

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from pydantic import ValidationError
from pydantic.alias_generators import to_camel

from src.service.modules.document_analysis.schemas import Requirement, SourceLocation

NUMERIC_FIELDS = frozenset(
    {"grade", "cumulativeGpa", "previousSemesterGpa", "age", "volunteerHours"}
)
STRING_FIELDS = frozenset({"department", "enrollmentStatus", "residenceAddress", "gender"})
INCOME_FIELD = "incomeBracket"
OTHER_FIELD = "other"
# 국적 구분. Backend는 이 field를 EQ와 아래 두 값으로만 받는다. TEXT, IN, 다른 값은 응답 전체를
# 버리게 만든다. 값으로 옮기지 못한 국적 조건은 other + TEXT로 보낸다.
NATIONALITY_FIELD = "nationalityType"
NATIONALITY_VALUES = frozenset({"KOREAN", "FOREIGNER"})
FIELDS = NUMERIC_FIELDS | STRING_FIELDS | {INCOME_FIELD, OTHER_FIELD, NATIONALITY_FIELD}
GPA_FIELDS = frozenset({"cumulativeGpa", "previousSemesterGpa"})
OPERATORS = frozenset({"GTE", "LTE", "EQ", "IN", "TEXT"})

# gpa_scale 컬럼은 DECIMAL(4,2)다.
MAX_GPA_SCALE = Decimal("99.99")
MAX_GPA_SCALE_DECIMAL_PLACES = 2
# Java String.length()는 UTF-16 코드 유닛 수를 센다. 이모지 하나는 2다.
MAX_SECTION_UTF16_UNITS = 255
# description, source_quote 컬럼은 TEXT다. Backend는 AI 응답의 길이를 검사하지 않는다.
MAX_TEXT_BYTES = 65_535
# Backend DTO의 page는 Java Integer다.
MAX_PAGE = 2**31 - 1
# expectedValue의 정수는 부호 있는 64비트 범위만 내보낸다. 파이썬 정수는 크기 제한이 없다.
MIN_INTEGER = -(2**63)
MAX_INTEGER = 2**63 - 1
# priority 등급(12/9 팀 합의). Backend는 Integer면 범위를 보지 않고 저장한다.
PRIORITIES = frozenset({1, 2, 3})
# 신청 기간 날짜의 모양. Backend는 길이 10인 값을 LocalDate로 읽는다.
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# Backend는 KST 시각을 UTC로 바꾼 뒤 연도가 1000~9999인지 본다. 하루가 밀려도 범위 안에 있게 한다.
MIN_PERIOD_YEAR = 1001
MAX_PERIOD_YEAR = 9998

_REQUIREMENT_FIELDS = (
    "field",
    "operator",
    "expected_value",
    "gpa_scale",
    "required",
    "description",
    "source_quote",
    "source_location",
    "priority",
)
_LOCATION_FIELDS = ("document_id", "page", "section")

# 로그에 그대로 남겨도 되는 field·operator 모양. 문장이 들어오면 남기지 않는다.
_LOGGABLE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")
MISSING_LABEL = "<없음>"
UNLOGGABLE_LABEL = "<형식 아님>"


@dataclass(frozen=True)
class RejectedRequirement:
    """계약을 어겨서 뺀 조건의 기록. 로그에 남겨도 되는 값만 담는다."""

    index: int
    field: str
    operator: str
    reason: str


@dataclass(frozen=True)
class ValidationResult:
    requirements: list[Requirement]
    requirements_complete: bool
    rejected: list[RejectedRequirement]


@dataclass(frozen=True)
class PeriodValidation:
    """응답으로 내보내도 되는 신청 기간 값. 어긴 값은 None이다."""

    start: str | None
    end: str | None
    text: str | None
    # 비운 이유(예: "format:application_end_at"). 값은 담지 않는다.
    cleared: tuple[str, ...]


class _Rejected(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def validate_requirements(
    requirements: Sequence[object],
    requirements_complete: object,
    document_ids: Collection[str],
) -> ValidationResult:
    """계약에 맞는 조건만 원래 순서대로 돌려준다.

    requirements_complete는 받은 값이 정확히 True이고 뺀 조건이 없을 때만 True다.
    원소가 어떤 값이어도 예외를 던지지 않고 그 원소만 뺀다.
    """
    known_document_ids = frozenset(document_ids)
    accepted: list[Requirement] = []
    rejected: list[RejectedRequirement] = []
    for index, item in enumerate(requirements):
        field_label = operator_label = UNLOGGABLE_LABEL
        try:
            raw = _to_raw(item, Requirement, _REQUIREMENT_KEYS, _REQUIREMENT_FIELDS)
            field_label = _label(raw["field"])
            operator_label = _label(raw["operator"])
            accepted.append(_check(raw, known_document_ids))
        except _Rejected as rejection:
            rejected.append(
                RejectedRequirement(index, field_label, operator_label, rejection.reason)
            )
        except Exception:  # 검사 중 어떤 오류가 나도 이 조건 하나만 뺀다
            rejected.append(
                RejectedRequirement(index, field_label, operator_label, "validator_error")
            )
    complete = requirements_complete is True and not rejected
    return ValidationResult(accepted, complete, rejected)


def validate_application_period(start: object, end: object, text: object) -> PeriodValidation:
    """신청 기간 세 값 가운데 계약에 맞는 것만 돌려준다. 어긴 값은 None으로 비운다.

    날짜를 비워도 원문은 남긴다. 어떤 값이 들어와도 예외를 던지지 않는다.
    """
    cleared: list[str] = []
    start_date = _period_date(start, "application_start_at", cleared)
    end_date = _period_date(end, "application_end_at", cleared)
    if start_date is not None and end_date is not None and start_date > end_date:
        # P. Backend도 시작이 마감보다 늦으면 둘 다 버린다.
        start_date = end_date = None
        cleared.append("period_order")
    return PeriodValidation(
        start=None if start_date is None else start_date.isoformat(),
        end=None if end_date is None else end_date.isoformat(),
        text=_period_text(text, cleared),
        cleared=tuple(cleared),
    )


def _period_date(value: object, name: str, cleared: list[str]) -> date | None:
    if value is None:
        return None
    if type(value) is not str:
        # B2. 문자열 자리에 다른 타입이 가면 Backend가 응답 전체를 버린다.
        cleared.append(f"type:{name}")
        return None
    parsed = None
    if _ISO_DATE.fullmatch(value):
        try:
            parsed = date.fromisoformat(value)
        except ValueError:  # 달력에 없는 날짜(2월 30일)
            parsed = None
    if parsed is None or not MIN_PERIOD_YEAR <= parsed.year <= MAX_PERIOD_YEAR:
        # P, D. Backend는 이런 값을 null로 저장한다. AI는 "YYYY-MM-DD"만 내보낸다.
        cleared.append(f"format:{name}")
        return None
    return parsed


def _period_text(value: object, cleared: list[str]) -> str | None:
    name = "application_period_text"
    if value is None:
        return None
    if type(value) is not str:
        cleared.append(f"type:{name}")
        return None
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError:
        # C2. 짝 없는 서러게이트는 JSON으로 내보낼 수 없다.
        cleared.append(f"invalid_unicode:{name}")
        return None
    if value.strip() == "":
        # P. Backend는 공백뿐인 원문을 저장하지 않는다.
        cleared.append(f"blank:{name}")
        return None
    if size > MAX_TEXT_BYTES:
        cleared.append(f"too_long:{name}")
        return None
    return value


def _key_map(names: tuple[str, ...]) -> dict[str, str]:
    """받는 키 이름(camelCase와 snake_case) -> 스키마 필드 이름."""
    return {**{to_camel(name): name for name in names}, **{name: name for name in names}}


_REQUIREMENT_KEYS = _key_map(_REQUIREMENT_FIELDS)
_LOCATION_KEYS = _key_map(_LOCATION_FIELDS)


def _to_raw(
    item: object, model: type, keys: Mapping[str, str], names: tuple[str, ...]
) -> dict[str, object]:
    """스키마 객체나 dict에서 값을 꺼내 필드 이름 -> 값 dict로 만든다. 없는 값은 None."""
    if isinstance(item, model):
        # model_construct로 만든 객체는 검증을 거치지 않았으므로 값을 꺼내 다시 검사한다.
        return {name: getattr(item, name, None) for name in names}
    if not isinstance(item, Mapping):
        raise _Rejected("not_an_object")
    raw: dict[str, object] = dict.fromkeys(names)
    seen: set[str] = set()
    for key, value in item.items():
        if type(key) is not str or key not in keys:
            raise _Rejected("unknown_key")
        name = keys[key]
        if name in seen:
            raise _Rejected("duplicate_key")
        seen.add(name)
        raw[name] = value
    return raw


def _label(value: object) -> str:
    if value is None:
        return MISSING_LABEL
    if type(value) is str and _LOGGABLE_NAME.fullmatch(value):
        return value
    return UNLOGGABLE_LABEL


def _is_number(value: object) -> bool:
    # bool은 int의 하위 타입이지만 JSON에서는 숫자가 아니다.
    return type(value) is int or type(value) is float


def _is_text(value: object) -> bool:
    return type(value) is str


def _require_text(value: object, name: str, *, optional: bool) -> None:
    if value is None:
        if optional:
            return
        raise _Rejected(name)
    if not _is_text(value):
        raise _Rejected(f"type:{name}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        # 짝 없는 서러게이트는 JSON으로 내보낼 수 없다.
        raise _Rejected(f"invalid_unicode:{name}") from None


def _check(raw: dict[str, object], document_ids: frozenset[str]) -> Requirement:
    field = raw["field"]
    operator = raw["operator"]
    expected = raw["expected_value"]
    scale = raw["gpa_scale"]
    required = raw["required"]
    description = raw["description"]
    source_quote = raw["source_quote"]
    priority = raw["priority"]

    # B2. 타입 (자동 변환 없음), C2. 내보낼 수 없는 문자열
    _require_text(field, "field", optional=False)
    _require_text(operator, "operator", optional=False)
    if required is None:
        raise _Rejected("required")
    if type(required) is not bool:
        raise _Rejected("type:required")
    _require_text(description, "description", optional=False)
    _require_text(source_quote, "source_quote", optional=True)
    if scale is not None and not _is_number(scale):
        raise _Rejected("type:gpa_scale")
    if type(scale) is float and not math.isfinite(scale):
        raise _Rejected("non_finite_number")
    if priority is not None and type(priority) is not int:
        # Backend의 priority는 Integer다. true, 2.0, "2"는 응답 전체를 버리게 만든다.
        raise _Rejected("type:priority")
    _check_expected_value_type(expected)
    location = _check_location(raw["source_location"], document_ids)

    # A3~A5
    if field not in FIELDS:
        raise _Rejected("field")
    if operator not in OPERATORS:
        raise _Rejected("operator")
    if description.strip() == "":
        raise _Rejected("description")

    # A6~A10
    _check_expected_value(field, operator, expected)
    if scale is not None and not _gpa_scale_is_valid(field, operator, expected, scale):
        raise _Rejected("gpa_scale")

    # D. priority는 1, 2, 3 또는 null
    if priority is not None and priority not in PRIORITIES:
        raise _Rejected("priority")

    # C3
    if len(description.encode("utf-8")) > MAX_TEXT_BYTES:
        raise _Rejected("too_long:description")
    if source_quote is not None and len(source_quote.encode("utf-8")) > MAX_TEXT_BYTES:
        raise _Rejected("too_long:source_quote")

    try:
        return Requirement.model_validate(
            {
                "field": field,
                "operator": operator,
                "expected_value": expected,
                "gpa_scale": scale,
                "required": required,
                "description": description,
                "source_quote": source_quote,
                "source_location": location,
                "priority": priority,
            }
        )
    except ValidationError:
        # Pydantic 오류 메시지에는 입력값이 들어 있어 이유로 쓰지 않는다.
        raise _Rejected("schema") from None


def has_valid_expected_value(field: str, operator: str, expected: object) -> bool:
    """값 조건의 expectedValue가 아래 두 검사(타입, operator별 값)를 통과하는지.

    후처리가 "값을 서로 비교해도 되는 조건"을 고를 때 쓴다. 통과하지 못한 조건은 후처리가 건드리지
    않고 그대로 두어, validate_requirements가 전과 같이 빼고 requirementsComplete를 낮춘다.
    """
    try:
        _check_expected_value_type(expected)
        _check_expected_value(field, operator, expected)
    except _Rejected:
        return False
    return True


def _check_expected_value_type(expected: object) -> None:
    """B2, C1, C2, C5. expectedValue는 null, 숫자, 문자열, 또는 숫자·문자열의 배열이다."""
    if expected is None:
        return
    values = expected if type(expected) is list else [expected]
    for value in values:
        if _is_text(value):
            _require_text(value, "expected_value", optional=False)
        elif not _is_number(value):
            raise _Rejected("type:expected_value")
        elif type(value) is float and not math.isfinite(value):
            raise _Rejected("non_finite_number")
        elif type(value) is int and not MIN_INTEGER <= value <= MAX_INTEGER:
            raise _Rejected("number_out_of_range")


def _check_expected_value(field: str, operator: str, expected: object) -> None:
    """A6~A9. ScholarshipConditionRules.isValid의 operator별 검사."""
    if field == NATIONALITY_FIELD:
        # 다른 문자열 field와 달리 TEXT도 받지 않는다.
        if operator != "EQ":
            raise _Rejected("operator_for_field")
        if not (_is_text(expected) and expected in NATIONALITY_VALUES):
            raise _Rejected("expected_value")
        return
    can_be_number = field in NUMERIC_FIELDS or field == INCOME_FIELD
    can_be_text = field in STRING_FIELDS or field == INCOME_FIELD
    if operator == "TEXT":
        valid = expected is None
    elif operator in ("GTE", "LTE"):
        if not can_be_number:
            raise _Rejected("operator_for_field")
        valid = _is_number(expected)
    elif operator == "EQ":
        valid = _is_valid_scalar(expected, can_be_number, can_be_text)
    else:
        valid = _is_valid_list(expected, can_be_number, can_be_text)
    if not valid:
        raise _Rejected("expected_value")


def _is_valid_scalar(value: object, can_be_number: bool, can_be_text: bool) -> bool:
    if _is_number(value):
        return can_be_number
    # Java isBlank()보다 조금 엄격하다(U+00A0 같은 줄바꿈 없는 공백도 공백으로 본다).
    return can_be_text and _is_text(value) and value.strip() != ""


def _is_valid_list(value: object, can_be_number: bool, can_be_text: bool) -> bool:
    if type(value) is not list or not value:
        return False
    numeric = _is_number(value[0])
    return all(
        _is_number(element) == numeric and _is_valid_scalar(element, can_be_number, can_be_text)
        for element in value
    )


def _to_decimal(value: int | float) -> Decimal:
    # Backend는 JSON에 찍힌 글자를 BigDecimal로 읽는다. repr()이 그 글자와 같은 값을 준다.
    return Decimal(value) if type(value) is int else Decimal(repr(value))


def _gpa_scale_is_valid(field: str, operator: str, expected: object, scale: int | float) -> bool:
    """A10. gpaScale은 학점 field에만, TEXT가 아닐 때만 쓸 수 있다. 유한한 수만 들어온다."""
    if field not in GPA_FIELDS or operator == "TEXT":
        return False
    limit = _to_decimal(scale)
    if not 0 < limit <= MAX_GPA_SCALE:
        return False
    # Java: scale.stripTrailingZeros().scale() <= 2
    if -limit.normalize().as_tuple().exponent > MAX_GPA_SCALE_DECIMAL_PLACES:
        return False
    values = expected if type(expected) is list else [expected]
    return not any(_is_number(value) and _to_decimal(value) > limit for value in values)


def _check_location(location: object, document_ids: frozenset[str]) -> dict[str, object] | None:
    """A11~A13, B1, B2, C4."""
    if location is None:
        return None
    if not isinstance(location, SourceLocation | Mapping):
        raise _Rejected("type:source_location")
    raw = _to_raw(location, SourceLocation, _LOCATION_KEYS, _LOCATION_FIELDS)
    document_id = raw["document_id"]
    page = raw["page"]
    section = raw["section"]

    _require_text(document_id, "source_location.document_id", optional=True)
    if page is not None and type(page) is not int:
        raise _Rejected("type:source_location.page")
    _require_text(section, "source_location.section", optional=True)

    if document_id is not None and document_id not in document_ids:
        raise _Rejected("source_location.document_id")
    if page is not None and (page < 1 or page > MAX_PAGE or document_id is None):
        raise _Rejected("source_location.page")
    if section is not None and len(section.encode("utf-16-le")) // 2 > MAX_SECTION_UTF16_UNITS:
        raise _Rejected("source_location.section")
    return raw
