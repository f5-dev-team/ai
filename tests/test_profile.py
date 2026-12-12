"""학생 정보로 의견(MET·NOT_MET)을 내도 되는지 가리는 규칙."""

import pytest

from src.service.modules.condition_analysis.profile import (
    PROFILE_KEYS_BY_FIELD,
    canonical_profile,
    has_values_for,
    may_judge,
)

INCOME = {
    "status": "CALCULATED",
    "year": 2026,
    "semester": 1,
    "scale": "TEN_BRACKETS",
    "bracket": "3",
}
NO_INCOME = {
    "status": "NOT_CALCULATED",
    "year": None,
    "semester": None,
    "scale": None,
    "bracket": None,
}
RESIDENCE = {"status": "REGISTERED", "sidoCode": "41", "sigunguCode": "41590"}


@pytest.mark.parametrize(
    ("field", "profile"),
    [
        ("grade", {"grade": 3}),
        ("gender", {"gender": "FEMALE"}),
        ("enrollmentStatus", {"enrollmentStatus": "ON_LEAVE"}),
        ("previousSemesterGpa", {"previousSemesterGpa": 3.8}),
        ("cumulativeGpa", {"cumulativeGpa": 0}),  # 0도 값이다
        ("age", {"birthDate": "2004-03-02"}),
        ("volunteerHours", {"volunteerMinutes": 0}),
        ("incomeBracket", {"incomeAssessment": INCOME}),
        ("incomeBracket", {"incomeAssessment": {**INCOME, "bracket": 0}}),  # 0도 값이다
        ("incomeBracket", {"incomeAssessment": {"bracket": "3"}}),
        # 구간이 없어도 특별 자격은 따로 본다.
        (
            "incomeBracket",
            {
                "incomeAssessment": {"status": "CALCULATED", "scale": "TEN_BRACKETS"},
                "specialEligibility": "NEAR_POOR",
            },
        ),
        ("incomeBracket", {"specialEligibility": "NEAR_POOR"}),
        ("incomeBracket", {"specialEligibility": "NONE"}),  # "둘 다 아님"은 값이다
        (
            "incomeBracket",
            {"incomeAssessment": NO_INCOME, "specialEligibility": "BASIC_LIVELIHOOD"},
        ),
        ("other", {"incomeAssessment": INCOME}),
        ("other", {"grade": None, "enrollmentStatus": "ENROLLED"}),
    ],
)
def test_opinion_is_allowed_when_the_student_value_is_there(field, profile):
    assert may_judge(field, profile) is True


@pytest.mark.parametrize(
    ("field", "profile"),
    [
        ("grade", {}),
        ("grade", {"grade": None}),
        ("grade", {"enrollmentStatus": "ENROLLED"}),  # 다른 항목의 값만 있다
        ("gender", {"gender": ""}),
        ("previousSemesterGpa", {"cumulativeGpa": 3.9}),
        ("age", {"birthDate": None}),
        ("incomeBracket", {"incomeAssessment": NO_INCOME}),
        ("incomeBracket", {"incomeAssessment": {**INCOME, "bracket": None}}),
        # 산정 상태와 구간 체계만 있고 구간이 없다. 구간이 아예 안 온 것도 값이 없는 것이다.
        ("incomeBracket", {"incomeAssessment": {"status": "CALCULATED", "scale": "TEN_BRACKETS"}}),
        ("incomeBracket", {"incomeAssessment": {"scale": "TEN_BRACKETS", "year": 2026}}),
        ("incomeBracket", {"incomeAssessment": "CALCULATED"}),
        ("other", {"incomeAssessment": {"status": "CALCULATED", "scale": "TEN_BRACKETS"}}),
        ("incomeBracket", {"incomeAssessment": {**INCOME, "status": "UNKNOWN"}}),
        ("incomeBracket", {"specialEligibility": "UNKNOWN"}),
        ("incomeBracket", {"incomeAssessment": None, "specialEligibility": None}),
        ("other", {}),
        ("other", {"incomeAssessment": NO_INCOME, "specialEligibility": "UNKNOWN"}),
        ("모르는 항목", {}),
    ],
)
def test_opinion_is_not_allowed_without_the_student_value(field, profile):
    assert may_judge(field, profile) is False


@pytest.mark.parametrize(
    ("field", "profile"),
    [
        ("department", {"departmentCode": "CS-01"}),
        ("residenceAddress", {"residence": RESIDENCE}),
    ],
)
def test_opinion_is_never_allowed_for_code_only_fields(field, profile):
    # 값은 있지만 코드라서 공고의 이름과 비교할 수 없다.
    assert has_values_for(field, profile) is True
    assert may_judge(field, profile) is False


def test_field_table_matches_what_backend_sends():
    # Backend ConditionRag.selectProfile과 같은 표(backend develop 7e03555)
    assert PROFILE_KEYS_BY_FIELD == {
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


def test_same_profile_in_another_key_order_gives_the_same_text():
    first = canonical_profile(
        {"grade": 3, "incomeAssessment": {"bracket": "3", "status": "CALCULATED"}}
    )
    second = canonical_profile(
        {"incomeAssessment": {"status": "CALCULATED", "bracket": "3"}, "grade": 3}
    )

    assert first == second
    assert first == '{"grade": 3, "incomeAssessment": {"bracket": "3", "status": "CALCULATED"}}'


def test_korean_values_stay_readable():
    assert canonical_profile({"incomeAssessment": {"bracket": "가"}}) == (
        '{"incomeAssessment": {"bracket": "가"}}'
    )
