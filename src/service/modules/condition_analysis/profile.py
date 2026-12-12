"""요청의 학생 정보(studentProfile)를 다루는 규칙.

Backend는 조건을 판단하는 데 필요한 항목만 골라 보낸다(ConditionRag.selectProfile). 이름, 학번,
계정 ID는 오지 않는다. 여기서는 그 값으로 의견(MET·NOT_MET)을 내도 되는지를 코드로 가린다.
LLM이 의견을 냈더라도 이 규칙에 걸리면 NEEDS_REVIEW로 내린다.

- 학과(department)와 거주지(residenceAddress)는 코드만 온다. 공고의 학과·지역 이름과 비교할 수
  없으므로 의견을 내지 않는다.
- 조건의 field에 해당하는 학생 값이 없거나 비어 있으면 의견을 내지 않는다.
- 소득 산정 정보(incomeAssessment)는 구간(bracket)이 있어야 값으로 본다. 산정 상태(status)와
  구간 체계(scale)만으로는 값이 아니다.
- field가 other처럼 정해진 항목이 없으면, 학생 값이 하나라도 있어야 의견을 낼 수 있다.

순수 함수만 둔다. 학생 정보를 로그에 남기지 않는다.
"""

import json
from collections.abc import Mapping
from typing import Any

# 학생 정보가 코드로만 오는 조건 항목. 공고의 이름과 비교할 수 없다.
CODE_ONLY_FIELDS = frozenset({"department", "residenceAddress"})

# 조건 항목 → 그 조건을 판단하는 데 쓰는 학생 정보 항목. Backend selectProfile과 같은 표다.
PROFILE_KEYS_BY_FIELD: dict[str, tuple[str, ...]] = {
    "department": ("departmentCode",),
    "age": ("birthDate",),
    "volunteerHours": ("volunteerMinutes",),
    "residenceAddress": ("residence",),
    "incomeBracket": ("incomeAssessment", "specialEligibility"),
    "grade": ("grade",),
    "gender": ("gender",),
    "enrollmentStatus": ("enrollmentStatus",),
    "previousSemesterGpa": ("previousSemesterGpa",),
    "cumulativeGpa": ("cumulativeGpa",),
}

# 값이 없다는 뜻으로 오는 것들
_EMPTY_VALUES = (None, "", "UNKNOWN", "NOT_CALCULATED")


def canonical_profile(profile: Mapping[str, Any]) -> str:
    """학생 정보를 항상 같은 글로 바꾼다(키 순서 고정). LLM 입력과 캐시 열쇠에 쓴다."""
    return json.dumps(profile, ensure_ascii=False, sort_keys=True, default=str)


def may_judge(field: str, profile: Mapping[str, Any]) -> bool:
    """이 조건에 MET·NOT_MET 의견을 내도 되는지."""
    return field not in CODE_ONLY_FIELDS and has_values_for(field, profile)


def has_values_for(field: str, profile: Mapping[str, Any]) -> bool:
    """조건을 판단할 학생 값이 있는지."""
    keys = PROFILE_KEYS_BY_FIELD.get(field)
    if keys is None:
        # 정해진 항목이 없는 조건(other): 값이 하나라도 있어야 한다.
        keys = tuple(profile)
    return any(_usable_item(key, profile.get(key)) for key in keys)


def _usable_item(key: str, value: Any) -> bool:
    if key == "incomeAssessment":
        return _usable_income(value)
    return _usable(value)


def _usable_income(value: Any) -> bool:
    """소득 산정 정보에 쓸 수 있는 구간이 있는지. status와 scale만 있으면 값이 없는 것이다."""
    if not isinstance(value, Mapping):
        return False
    if "status" in value and value["status"] in _EMPTY_VALUES:
        return False
    return _usable(value.get("bracket"))


def _usable(value: Any) -> bool:
    if isinstance(value, Mapping):
        if "status" in value and value["status"] in _EMPTY_VALUES:
            return False
        if "bracket" in value:
            # 소득 산정 정보는 구간이 있어야 쓸 수 있다.
            return _usable(value["bracket"])
        return any(_usable(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_usable(item) for item in value)
    if isinstance(value, str):
        return value.strip() not in _EMPTY_VALUES
    return value is not None
