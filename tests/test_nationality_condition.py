"""국적 조건(nationalityType)이 어떤 경로를 거쳐도 Backend가 받는 모양으로만 나가는지 확인한다.

Backend(ScholarshipConditionRules.java:22-25, f02be72)는 nationalityType을 EQ + "KOREAN"/"FOREIGNER"
+ gpaScale null로만 받는다. 하나라도 어기면 그 조건만이 아니라 그 공고의 응답 전체를 버린다.
다른 문자열 field는 TEXT도 받으므로, 값 조건을 TEXT로 낮추는 코드가 field를 그대로 두면 국적에서만
응답 전체가 버려진다.

경로마다 사례를 하나 이상 둔다: LLM 출력, 조건 하나 후처리(제외·우대·절차·끊긴 "또는"·제외 제목),
공고 단위 규칙(A1), 첨부 병합, 중복 제거. 추출기 전체를 가짜 LLM으로 돌린다. 네트워크 없음.
"""

import itertools

import pytest

from src.service.modules.document_analysis.analyzer import AnalysisOutput
from src.service.modules.document_analysis.contract_validator import validate_requirements
from src.service.modules.document_analysis.extractor import ConditionExtractor
from src.service.modules.document_analysis.postprocess import refine, refine_group
from src.service.modules.document_analysis.schemas import Requirement, SourceLocation
from tests.fakes import FakeClock
from tests.llm_fakes import FakeLlmClient, cond
from tests.source_fakes import body_source, hwp_source, make_input, pdf_source

FIELD = "nationalityType"
# NationalityType.java
BACKEND_VALUES = ("KOREAN", "FOREIGNER")
DOCUMENT_IDS = {"3001", "3002"}


def backend_accepts(requirement: Requirement) -> bool:
    """ScholarshipConditionRules.isValid의 국적 분기를 옮긴 것. 검증기의 상수를 쓰지 않는다."""
    if requirement.field != FIELD:
        return True
    return (
        requirement.gpa_scale is None
        and requirement.operator == "EQ"
        and type(requirement.expected_value) is str
        and requirement.expected_value in BACKEND_VALUES
    )


def assert_backend_keeps_the_response(requirements: list[Requirement]) -> None:
    broken = [
        (r.field, r.operator, r.expected_value) for r in requirements if not backend_accepts(r)
    ]
    assert broken == []
    # 응답을 내보내기 직전의 계약 검사(jobs.py)에서도 빠지는 조건이 없다.
    assert validate_requirements(requirements, True, DOCUMENT_IDS).rejected == []


def extract(llm: FakeLlmClient, *sources, **options) -> AnalysisOutput:
    clock = FakeClock()
    extractor = ConditionExtractor(llm, clock=clock, sleep=clock.advance, **options)
    output = extractor(make_input(*sources))
    assert_backend_keeps_the_response(output.requirements)
    return output


def shape(output: AnalysisOutput) -> list[tuple[object, ...]]:
    return [
        (r.field, r.operator, r.expected_value, r.required, r.source_quote)
        for r in output.requirements
    ]


def nat(quote: str, operator: str = "EQ", expected: object = "KOREAN", **options) -> dict:
    options.setdefault("description", "국적 조건")
    return cond(quote, FIELD, operator, expected, **options)


# ---------- 1. LLM 출력: 계약에 맞는 조건은 그대로 나간다 ----------

BODY = (
    "지원 자격: 대한민국 국적자로서 3학년 이상인 자. 대한민국 국적자(4.5 만점 기준). "
    "재학 중인 외국인 유학생. 대한민국 국적 보유자(복수국적자 지원 가능)."
)


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        pytest.param(
            nat("대한민국 국적자"), (FIELD, "EQ", "KOREAN", True, "대한민국 국적자"), id="KOREAN"
        ),
        pytest.param(
            nat("외국인 유학생", expected="FOREIGNER"),
            (FIELD, "EQ", "FOREIGNER", True, "외국인 유학생"),
            id="FOREIGNER",
        ),
        pytest.param(
            nat("외국인 유학생", expected="FOREIGNER", required=False),
            (FIELD, "EQ", "FOREIGNER", False, "외국인 유학생"),
            id="필수가 아닌 조건",
        ),
    ],
)
def test_nationality_value_condition_within_the_contract_is_kept(condition, expected):
    output = extract(FakeLlmClient([[condition]]), body_source(BODY))

    assert shape(output) == [expected]
    assert output.requirements_complete is True


# ---------- 2. LLM 출력: EQ + 두 값이 아니면 other + TEXT로 바꾼다 ----------

LLM_SHAPES = [
    pytest.param("TEXT", None, id="TEXT null"),
    pytest.param("TEXT", "KOREAN", id="TEXT에 값이 붙음"),
    pytest.param("IN", ["KOREAN"], id="IN 값 하나"),
    pytest.param("IN", ["KOREAN", "FOREIGNER"], id="IN 두 값"),
    pytest.param("IN", [], id="IN 빈 배열"),
    pytest.param("GTE", "KOREAN", id="GTE"),
    pytest.param("LTE", 1, id="LTE 숫자"),
    pytest.param("EQ", None, id="EQ null"),
    pytest.param("EQ", "한국", id="EQ 한국"),
    pytest.param("EQ", "korean", id="EQ 소문자"),
    pytest.param("EQ", "KOREAN ", id="EQ 뒤 공백"),
    pytest.param("EQ", "OTHER", id="EQ OTHER"),
    pytest.param("EQ", 1, id="EQ 숫자"),
    pytest.param("EQ", 0, id="EQ 0"),
]
QUOTE = "대한민국 국적 보유자(복수국적자 지원 가능)"


@pytest.mark.parametrize(("operator", "expected"), LLM_SHAPES)
def test_nationality_in_any_other_shape_becomes_other_text(operator, expected):
    llm = FakeLlmClient([[nat(QUOTE, operator, expected)]])

    output = extract(llm, body_source(BODY))

    # 문장은 잃지 않는다. 빠진 조건이 아니므로 requirementsComplete도 그대로다.
    assert shape(output) == [("other", "TEXT", None, True, QUOTE)]
    assert output.requirements_complete is True


@pytest.mark.parametrize(("operator", "expected"), LLM_SHAPES)
def test_nationality_in_any_other_shape_is_converted_without_the_postprocess(operator, expected):
    # 후처리를 끈 비교 실행에서도 Backend가 받지 않는 모양은 나가지 않는다.
    llm = FakeLlmClient([[nat(QUOTE, operator, expected)]])

    output = extract(llm, body_source(BODY), refine=False)

    assert shape(output) == [("other", "TEXT", None, True, QUOTE)]


def test_gpa_scale_on_a_nationality_condition_is_cleared():
    # 인용문에 그 숫자가 있어도 국적에는 만점이 없다. 그대로 두면 조건이 계약 검사에서 빠진다.
    quote = "대한민국 국적자(4.5 만점 기준)"

    output = extract(FakeLlmClient([[nat(quote, scale=4.5)]]), body_source(BODY))

    assert shape(output) == [(FIELD, "EQ", "KOREAN", True, quote)]
    assert output.requirements[0].gpa_scale is None
    assert output.requirements_complete is True


def test_other_fields_keep_their_own_field_when_they_are_text():
    # 국적만 field를 옮긴다. 다른 field의 TEXT는 Backend가 받는다.
    llm = FakeLlmClient([[cond("재학 중인 외국인 유학생", "enrollmentStatus", "TEXT", None)]])

    output = extract(llm, body_source(BODY))

    assert shape(output) == [("enrollmentStatus", "TEXT", None, True, "재학 중인 외국인 유학생")]


# ---------- 3. 조건 하나 후처리: 값 조건을 낮추는 규칙마다 ----------

LOWERED = [
    pytest.param(
        "지원 자격: 대한민국 국적자(영주권자 수급 불가)",
        nat("대한민국 국적자(영주권자 수급 불가)"),
        True,
        id="구절의 제외 표지(불가)",
    ),
    pytest.param(
        "선발 대상에서 외국인 제외",
        nat("외국인 제외", expected="FOREIGNER", description="외국인은 지원할 수 없다"),
        True,
        id="제외 문장이 FOREIGNER로 뽑힘",
    ),
    pytest.param(
        "선발 대상에서 외국인 제외",
        nat("외국인 제외", expected="KOREAN", description="외국인은 지원할 수 없다"),
        True,
        id="제외 문장이 KOREAN으로 뒤집혀 뽑힘",
    ),
    pytest.param(
        "선발 기준: 외국인 유학생 우대",
        nat("외국인 유학생 우대", expected="FOREIGNER", description="외국인 유학생"),
        True,
        id="필수로 뽑혔는데 구절에 우대 표지",
    ),
    pytest.param(
        "선발 기준: 외국인 유학생 우대",
        nat("외국인 유학생 우대", expected="FOREIGNER", description="외국인 유학생 우대"),
        False,
        id="필수로 뽑혔는데 설명에 우대 표지",
    ),
    pytest.param(
        "지원 자격: 대한민국 국적자로서 추천서 첨부가 가능한 자",
        nat("대한민국 국적자로서 추천서 첨부가 가능한 자"),
        True,
        id="절차 표지가 섞임",
    ),
    pytest.param(
        "지원 자격: 대한민국 국적자 또는 영주권을 가진 자",
        nat("대한민국 국적자 또는"),
        True,
        id="또는에서 끊긴 구절",
    ),
]


@pytest.mark.parametrize(("body", "condition", "required"), LOWERED)
def test_lowered_nationality_condition_moves_to_other(body, condition, required):
    output = extract(FakeLlmClient([[condition]]), body_source(body))

    assert shape(output) == [("other", "TEXT", None, required, condition["sourceQuote"])]
    assert output.requirements_complete is True


def test_nationality_condition_under_an_exclusion_title_moves_to_other():
    # 제외라는 말이 목록 제목에만 있다. 인용문은 "외국인"뿐이다.
    body = "□ 지원자격 1) 3학년 이상 □ 선발제외대상 1) 휴학생 2) 외국인 □ 제출서류 1) 신청서"
    llm = FakeLlmClient([[nat("외국인", expected="FOREIGNER", description="외국인")]])

    output = extract(llm, body_source(body))

    assert shape(output) == [("other", "TEXT", None, True, "외국인")]
    assert output.requirements[0].description == "선발제외대상: 외국인"


def test_optional_nationality_preference_stays_a_value_condition():
    # 국적 우대는 nationalityType + EQ + required false로 나간다(12/13 Backend와 정한 형식).
    # Backend는 우대 조건을 판정에 넣지 않는다(AnalysisWorkerIntegrationTest: 불일치여도 ELIGIBLE).
    quote = "외국인 유학생 우대"
    llm = FakeLlmClient(
        [[nat(quote, expected="FOREIGNER", required=False, description="외국인 유학생 우대")]]
    )

    output = extract(llm, body_source(f"선발 기준: {quote}"))

    assert shape(output) == [(FIELD, "EQ", "FOREIGNER", False, quote)]
    assert output.requirements[0].priority == 3


def test_optional_nationality_preference_is_still_lowered_by_an_exclusion_marker():
    quote = "외국인 유학생 우대(교환학생 제외)"
    llm = FakeLlmClient([[nat(quote, expected="FOREIGNER", required=False)]])

    output = extract(llm, body_source(f"선발 기준: {quote}"))

    assert shape(output) == [("other", "TEXT", None, False, quote)]


def test_other_preference_value_conditions_are_still_lowered_to_text():
    # 예외는 국적뿐이다. 다른 field의 우대는 지금처럼 TEXT로 낮춘다.
    quote = "3학년 이상 우대"
    llm = FakeLlmClient([[cond(quote, "grade", "GTE", 3, required=False, description=quote)]])

    output = extract(llm, body_source(f"선발 기준: {quote}"))

    assert shape(output) == [("grade", "TEXT", None, False, quote)]


# ---------- 4. 공고 단위 규칙(A1)과 첨부 병합 ----------

BOTH_BODY = "모집 대상: 내국인 학생 및 외국인 유학생"
BOTH_PDF = "선발 기준: 외국 국적의 학부생"


def test_korean_and_foreigner_required_in_one_source_are_both_lowered():
    # 둘 다 필수 EQ로 두면 Backend가 AND로 묶어 모든 학생이 부적격이 된다.
    llm = FakeLlmClient(
        [[nat("내국인 학생"), nat("외국인 유학생", expected="FOREIGNER")]],
    )

    output = extract(llm, body_source(BOTH_BODY))

    assert shape(output) == [
        ("other", "TEXT", None, True, "내국인 학생"),
        ("other", "TEXT", None, True, "외국인 유학생"),
    ]
    assert output.requirements_complete is True


@pytest.mark.parametrize("body_first", [True, False])
def test_korean_in_the_body_and_foreigner_in_an_attachment_are_both_lowered(body_first):
    llm = FakeLlmClient(
        by_marker={
            "모집 대상:": [[nat("내국인 학생")]],
            "선발 기준:": [[nat("외국 국적의 학부생", expected="FOREIGNER")]],
        }
    )
    sources = [body_source(BOTH_BODY), pdf_source("3001", [BOTH_PDF])]
    if not body_first:
        sources.reverse()

    output = extract(llm, *sources)

    assert sorted(shape(output)) == [
        ("other", "TEXT", None, True, "내국인 학생"),
        ("other", "TEXT", None, True, "외국 국적의 학부생"),
    ]


def test_required_korean_next_to_an_optional_foreigner_is_not_a_conflict():
    # 공고 단위 규칙은 필수 조건만 본다. 우대는 판정에 들어가지 않는다.
    llm = FakeLlmClient(
        [[nat("내국인 학생"), nat("외국인 유학생", expected="FOREIGNER", required=False)]],
    )

    output = extract(llm, body_source(BOTH_BODY))

    assert shape(output) == [
        (FIELD, "EQ", "KOREAN", True, "내국인 학생"),
        (FIELD, "EQ", "FOREIGNER", False, "외국인 유학생"),
    ]


def test_a_malformed_nationality_condition_does_not_pull_a_good_one_down():
    # LLM이 한쪽을 IN으로 냈다. 그 조건만 other + TEXT가 되고, 맞는 EQ는 값 조건으로 남는다.
    llm = FakeLlmClient(
        [[nat("내국인 학생"), nat("외국인 유학생", "IN", ["FOREIGNER"])]],
    )

    output = extract(llm, body_source(BOTH_BODY))

    assert shape(output) == [
        (FIELD, "EQ", "KOREAN", True, "내국인 학생"),
        ("other", "TEXT", None, True, "외국인 유학생"),
    ]


# ---------- 5. 중복 제거 ----------

SAME_BODY = "신청 대상: 대한민국 국적을 가진 3학년 이상 학생"
SAME_PDF = (
    "지원 대상: 대한민국 국적자로, 대학교에 재학 중인 자. 대한민국 국적자(영주권자 수급 불가)"
)
SAME_HWP = "자격 요건: 대한민국 국적자로서 국내 대학 재학생"


def test_same_nationality_value_from_several_sources_is_kept_once_from_the_body():
    # Backend는 국적을 값만으로 판정한다. 출처마다 표현이 달라도 같은 조건이다.
    llm = FakeLlmClient(
        by_marker={
            "신청 대상:": [[nat("대한민국 국적을 가진")]],
            "지원 대상:": [[nat("대한민국 국적자로")]],
            "자격 요건:": [[nat("대한민국 국적자로서")]],
        }
    )

    output = extract(
        llm, body_source(SAME_BODY), pdf_source("3001", [SAME_PDF]), hwp_source("3002", SAME_HWP)
    )

    assert shape(output) == [(FIELD, "EQ", "KOREAN", True, "대한민국 국적을 가진")]
    assert output.requirements[0].source_location is None


def test_value_condition_and_its_lowered_copy_from_an_attachment_both_stay():
    # 첨부의 구절에는 단서(불가)가 붙어 TEXT로 낮춰진다. 본문의 EQ와는 다른 조건으로 남는다.
    llm = FakeLlmClient(
        by_marker={
            "신청 대상:": [[nat("대한민국 국적을 가진")]],
            "지원 대상:": [[nat("대한민국 국적자(영주권자 수급 불가)")]],
        }
    )

    output = extract(llm, body_source(SAME_BODY), pdf_source("3001", [SAME_PDF]))

    assert shape(output) == [
        (FIELD, "EQ", "KOREAN", True, "대한민국 국적을 가진"),
        ("other", "TEXT", None, True, "대한민국 국적자(영주권자 수급 불가)"),
    ]
    assert output.requirements[1].source_location == SourceLocation(
        document_id="3001", page=1, section=None
    )


def test_identical_nationality_conditions_in_one_source_are_kept_once():
    llm = FakeLlmClient([[nat("대한민국 국적을 가진"), nat("대한민국 국적을 가진")]])

    output = extract(llm, body_source(SAME_BODY))

    assert shape(output) == [(FIELD, "EQ", "KOREAN", True, "대한민국 국적을 가진")]


# ---------- 6. 후처리 함수: 어떤 구절·값·필수 여부에서도 ----------

MARKER_QUOTES = [
    "대한민국 국적자",
    "외국인 유학생",
    "외국인 제외",
    "대한민국 국적자(영주권자 수급 불가)",
    "외국인 유학생 우대",
    "대한민국 국적자 우선 선발",
    "대한민국 국적자로서 재학증명서를 제출한 자",
    "대한민국 국적자 또는",
    "외국인은 선발하지 않음",
    "외국인 유학생 가산점 5점",
    "대한민국 국적자만 신청 가능",
]
DESCRIPTIONS = ["국적 조건", "외국인 유학생 우대", "외국인은 지원할 수 없다"]


def requirement(quote: str, value: str, required: bool, description: str) -> Requirement:
    return Requirement(
        field=FIELD,
        operator="EQ",
        expected_value=value,
        gpa_scale=None,
        required=required,
        description=description,
        source_quote=quote,
        source_location=None,
    )


ALL_CASES = [
    requirement(quote, value, required, description)
    for quote, value, required, description in itertools.product(
        MARKER_QUOTES, BACKEND_VALUES, (True, False), DESCRIPTIONS
    )
]


@pytest.mark.parametrize("title", [None, "선발제외대상", "지원 결격 사유"])
def test_refine_never_leaves_nationality_in_a_shape_the_backend_rejects(title):
    lowered = 0
    for case in ALL_CASES:
        refined = refine(case, exclusion_title=title).requirement
        if refined is None:
            continue
        assert backend_accepts(refined), (case.source_quote, case.description, title)
        if refined.field != FIELD:
            # 낮춰졌으면 정해진 항목이 없는 확인 필요 조건이다.
            assert (refined.field, refined.operator, refined.expected_value) == (
                "other",
                "TEXT",
                None,
            )
            lowered += 1
    # 이 표가 낮추는 경로를 실제로 지나갔는지(전부 그대로 통과하면 아무것도 확인하지 못한다).
    assert lowered > 0
    assert_backend_keeps_the_response(
        [
            refined
            for case in ALL_CASES
            if (refined := refine(case, exclusion_title=title).requirement) is not None
        ]
    )


def test_refine_group_never_leaves_nationality_in_a_shape_the_backend_rejects():
    grade = Requirement(
        field="grade",
        operator="GTE",
        expected_value=3,
        gpa_scale=None,
        required=True,
        description="3학년 이상",
        source_quote="3학년 이상",
        source_location=None,
    )
    for size in (1, 2, 3):
        for group in itertools.product(ALL_CASES[::7], repeat=size):
            grouped = refine_group([grade, *group]).requirements
            assert all(backend_accepts(item) for item in grouped)
            # 다른 field의 조건은 건드리지 않는다.
            assert grouped[0] == grade
