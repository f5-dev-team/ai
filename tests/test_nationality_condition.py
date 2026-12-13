"""국적 조건(nationalityType)이 어떤 경로를 거쳐도 Backend가 받는 모양으로만 나가는지 확인한다.

Backend(ScholarshipConditionRules.java:22-25, f02be72)는 nationalityType을 EQ + "KOREAN"/"FOREIGNER"
+ gpaScale null로만 받는다. 하나라도 어기면 그 조건만이 아니라 그 공고의 응답 전체를 버린다.
다른 문자열 field는 TEXT도 받으므로, 값 조건을 TEXT로 낮추는 코드가 field를 그대로 두면 국적에서만
응답 전체가 버려진다.

경로마다 사례를 하나 이상 둔다: LLM 출력, 조건 하나 후처리(제외·우대·절차·끊긴 "또는"·제외 제목),
공고 단위 규칙(A1), 첨부 병합, 중복 제거. 추출기 전체를 가짜 LLM으로 돌린다. 네트워크 없음.

7번은 12/13 실제 실행(프롬프트 v5)에서 나온 틀린 EQ의 모양이다. 모델이 프롬프트를 어겨도 코드가
막는지 본다. 문장은 공고 원문을 그대로 옮기지 않고 고쳐 썼다.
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
    "재학 중인 외국인 유학생. 대한민국 국적 보유자(복수국적자 지원 가능). "
    "선발 기준: 외국인 유학생 우대."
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
            nat("외국인 유학생 우대", expected="FOREIGNER", required=False),
            (FIELD, "EQ", "FOREIGNER", False, "외국인 유학생 우대"),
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
BOTH_PDF = "선발 기준: 외국인 유학생"
BOTH_WITH_PREFERENCE = "모집 대상: 내국인 학생. 선발 기준: 외국인 유학생 우대"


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
            "선발 기준:": [[nat("외국인 유학생", expected="FOREIGNER")]],
        }
    )
    sources = [body_source(BOTH_BODY), pdf_source("3001", [BOTH_PDF])]
    if not body_first:
        sources.reverse()

    output = extract(llm, *sources)

    assert sorted(shape(output)) == [
        ("other", "TEXT", None, True, "내국인 학생"),
        ("other", "TEXT", None, True, "외국인 유학생"),
    ]


def test_required_korean_next_to_an_optional_foreigner_is_not_a_conflict():
    # 공고 단위 규칙은 필수 조건만 본다. 우대는 판정에 들어가지 않는다.
    llm = FakeLlmClient(
        [[nat("내국인 학생"), nat("외국인 유학생 우대", expected="FOREIGNER", required=False)]],
    )

    output = extract(llm, body_source(BOTH_WITH_PREFERENCE))

    assert shape(output) == [
        (FIELD, "EQ", "KOREAN", True, "내국인 학생"),
        (FIELD, "EQ", "FOREIGNER", False, "외국인 유학생 우대"),
    ]


def test_korean_next_to_a_foreigner_written_as_in_are_both_lowered():
    # LLM이 한쪽을 IN으로 냈다. 두 집단이 모두 대상이므로 KOREAN만 남기면 외국인 유학생이 부적격이
    # 된다(PR #26 리뷰). IN은 EQ로 펴져 공고 단위 규칙이 둘 다 낮추고, "내국인 학생" 뒤의 "및 외국인
    # 유학생"도 KOREAN을 낮춘다.
    llm = FakeLlmClient(
        [[nat("내국인 학생"), nat("외국인 유학생", "IN", ["FOREIGNER"])]],
    )

    output = extract(llm, body_source(BOTH_BODY))

    assert shape(output) == [
        ("other", "TEXT", None, True, "내국인 학생"),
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


TAILS = [(), ("(복수국적자 지원 가능)",), (" 유학생 중 3학년 이상",), ("", " 유학생")]


@pytest.mark.parametrize("tails", TAILS)
@pytest.mark.parametrize("title", [None, "선발제외대상", "지원 결격 사유"])
def test_refine_never_leaves_nationality_in_a_shape_the_backend_rejects(title, tails):
    lowered = 0
    for case in ALL_CASES:
        refined = refine(case, exclusion_title=title, quote_tails=tails).requirement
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
            if (refined := refine(case, exclusion_title=title, quote_tails=tails).requirement)
            is not None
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


# ---------- 7. 12/13 실제 실행에서 나온 틀린 EQ의 모양 ----------

# G1: 인용문이나 설명에 두 값으로 가를 수 없게 하는 말이 있다.
AMBIGUOUS_QUOTES = [
    "대한민국 국적을 보유했었거나 현재 보유한 재외 한국인(또는 그 자녀)",
    "대한민국 국적자(복수국적자 지원 가능)",
    "대한민국 국적자 및 재외국민",
    "재외동포 학생",
    "대한민국 국적자 또는 영주권을 가진 외국인 유학생",
    "한국 국적을 가졌던 사람",
    "국적 불문 유학생",
]


@pytest.mark.parametrize("quote", AMBIGUOUS_QUOTES)
@pytest.mark.parametrize("value", BACKEND_VALUES)
def test_nationality_with_an_ambiguous_word_in_the_quote_moves_to_other(quote, value):
    output = extract(
        FakeLlmClient([[nat(quote, expected=value)]]), body_source(f"응모 자격: {quote}")
    )

    assert shape(output) == [("other", "TEXT", None, True, quote)]
    assert output.requirements_complete is True


def test_nationality_with_an_ambiguous_word_only_in_the_description_moves_to_other():
    llm = FakeLlmClient([[nat("대한민국 국적자", description="대한민국 국적자(복수국적 포함)")]])

    output = extract(llm, body_source("응모 자격: 대한민국 국적자"))

    assert shape(output) == [("other", "TEXT", None, True, "대한민국 국적자")]


# G2: 모델이 단서를 잘라 내고 국적 부분만 인용했다. 단서는 원문에서 인용문 바로 뒤에 있다.
CUT_QUOTE = "대한민국 국적 보유자"
CUT_NOTES = [
    pytest.param(
        "4. 지원자격 - 대한민국 국적 보유자(복수국적자 지원 가능) - 학부 2, 3학년",
        id="바로 뒤 괄호",
    ),
    pytest.param("○ 대한민국 국적 보유자 ※복수국적자 지원 가능\n○ 학부 2, 3학년", id="같은 줄 ※"),
    pytest.param("○ 대한민국 국적 보유자\n※ 재외국민 포함\n○ 학부 2, 3학년", id="다음 줄 ※"),
    pytest.param("대한민국 국적 보유자. 단, 영주권자는 별도 심사", id="단으로 이어지는 문장"),
    pytest.param(
        "1) 대한민국 국적 보유자로서 3학년 2) 대한민국 국적 보유자(복수국적자 지원 가능)",
        id="인용문이 두 곳에 있고 한 곳에만 단서",
    ),
]


@pytest.mark.parametrize("text", CUT_NOTES)
@pytest.mark.parametrize("attached", [False, True])
def test_nationality_whose_note_was_cut_from_the_quote_moves_to_other(text, attached):
    source = pdf_source("3001", [text]) if attached else body_source(text)

    output = extract(FakeLlmClient([[nat(CUT_QUOTE)]]), source)

    assert shape(output) == [("other", "TEXT", None, True, CUT_QUOTE)]
    assert output.requirements_complete is True


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("4. 지원자격 - 대한민국 국적 보유자 - 학부 2, 3학년", id="단서 없음"),
        pytest.param(
            "대한민국 국적 보유자. 재외국민 특별전형 입학자는 별도 공고를 따른다.",
            id="다음 문장의 낱말",
        ),
        pytest.param(
            "○ 대한민국 국적 보유자\n○ 복수전공자, 재외국민 전형 입학자 포함",
            id="다음 항목의 낱말",
        ),
        pytest.param("대한민국 국적 보유자(만 18세 이상)", id="국적과 무관한 괄호"),
    ],
)
def test_nationality_without_a_note_right_after_the_quote_stays_a_value_condition(text):
    output = extract(FakeLlmClient([[nat(CUT_QUOTE)]]), body_source(text))

    assert shape(output) == [(FIELD, "EQ", "KOREAN", True, CUT_QUOTE)]


# G3: 모델이 우대라고 냈는데 구절에 우대 표지가 없다.
# 예문에는 다른 낮춤 규칙(절차·제외)의 표지를 넣지 않는다. 넣으면 그 규칙이 먼저 낮춰 이 규칙을
# 확인하지 못한다.
@pytest.mark.parametrize(
    ("text", "quote", "value"),
    [
        pytest.param(
            "유의 사항: 국문 작성 원칙(외국인은 영문으로 작성 가능)",
            "외국인은 영문으로 작성 가능",
            "FOREIGNER",
            id="안내 문장",
        ),
        pytest.param("신청 대상: 외국인 유학생", "외국인 유학생", "FOREIGNER", id="자격 문장"),
        pytest.param("신청 대상: 대한민국 국적자", "대한민국 국적자", "KOREAN", id="KOREAN"),
    ],
)
def test_optional_nationality_without_a_preference_marker_moves_to_other(text, quote, value):
    llm = FakeLlmClient([[nat(quote, expected=value, required=False)]])

    output = extract(llm, body_source(text))

    assert shape(output) == [("other", "TEXT", None, False, quote)]


@pytest.mark.parametrize("value", BACKEND_VALUES)
def test_optional_nationality_with_the_marker_only_in_the_description_moves_to_other(value):
    # 우대라는 말이 설명에만 있다. 다른 field의 우대와 같은 규칙(TEXT + required false)을 따른다.
    llm = FakeLlmClient(
        [[nat("외국인 유학생", expected=value, required=False, description="외국인 유학생 우대")]]
    )

    output = extract(llm, body_source("선발 기준: 외국인 유학생"))

    assert shape(output) == [("other", "TEXT", None, False, "외국인 유학생")]


@pytest.mark.parametrize(
    ("quote", "value"),
    [
        ("외국인 유학생 우대", "FOREIGNER"),
        ("외국인 우대", "FOREIGNER"),
        ("대한민국 국적자 우선 선발", "KOREAN"),
        ("내국인 가산점 3점", "KOREAN"),
    ],
)
def test_optional_nationality_with_a_preference_marker_in_the_quote_is_kept(quote, value):
    # 필수 FOREIGNER의 "유학생" 규칙은 우대에는 쓰지 않는다. 우대는 판정에 들어가지 않는다.
    llm = FakeLlmClient([[nat(quote, expected=value, required=False)]])

    output = extract(llm, body_source(f"선발 기준: {quote}"))

    assert shape(output) == [(FIELD, "EQ", value, False, quote)]


# G4: 필수 FOREIGNER는 "외국인 유학생"일 때만 값 조건으로 둔다.
@pytest.mark.parametrize(
    ("text", "quote"),
    [
        pytest.param(
            "외국인 대학생을 위한 ○○ 현지 여름 과정 장학금 2027 - 지원자격: 학사 과정 학생",
            "외국인 대학생을 위한",
            id="사업 이름",
        ),
        pytest.param("신청 대상: 외국인", "외국인", id="외국인 한 낱말"),
        pytest.param("신청 대상: 외국 국적의 학부생", "외국 국적의 학부생", id="유학생이 아님"),
        pytest.param(
            "글로벌 외국인 장학금 안내. 신청 대상: 외국인 유학생",
            "외국인",
            id="인용문이 두 곳에 있고 한 곳만 유학생으로 이어짐",
        ),
        pytest.param(
            "신청 대상: 외국인 (교환학생·유학생 포함)", "외국인", id="유학생이 괄호 안에만 있음"
        ),
    ],
)
def test_required_foreigner_that_is_not_about_foreign_students_moves_to_other(text, quote):
    llm = FakeLlmClient([[nat(quote, expected="FOREIGNER", description="외국인이어야 한다")]])

    output = extract(llm, body_source(text))

    assert shape(output) == [("other", "TEXT", None, True, quote)]
    assert output.requirements_complete is True


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        pytest.param(
            "신청 대상: 재학 중인 외국인 유학생", "재학 중인 외국인 유학생", id="인용문에 유학생"
        ),
        pytest.param("신청 대상: 외국인유학생", "외국인유학생", id="붙여 쓴 유학생"),
        pytest.param("신청 대상: 외국인 유학생 중 3학년 이상", "외국인", id="바로 뒤가 유학생"),
        pytest.param(
            "외국인 유학생 장학금 안내. 신청 대상: 외국인 유학생",
            "외국인",
            id="두 곳 모두 유학생으로 이어짐",
        ),
    ],
)
def test_required_foreigner_about_foreign_students_stays_a_value_condition(text, quote):
    llm = FakeLlmClient([[nat(quote, expected="FOREIGNER", description="외국인 유학생")]])

    output = extract(llm, body_source(text))

    assert shape(output) == [(FIELD, "EQ", "FOREIGNER", True, quote)]


def test_required_korean_does_not_need_the_foreign_student_word():
    output = extract(FakeLlmClient([[nat("내국인 학생")]]), body_source("모집 대상: 내국인 학생"))

    assert shape(output) == [(FIELD, "EQ", "KOREAN", True, "내국인 학생")]


def test_refine_without_the_source_treats_a_bare_foreigner_as_not_a_student():
    # 원문에서 뒤 글을 찾지 못했으면(quote_tails 없음) 인용문만으로 판단한다.
    bare = requirement("외국인", "FOREIGNER", True, "외국인이어야 한다")
    student = requirement("외국인 유학생", "FOREIGNER", True, "외국인 유학생")

    assert refine(bare).requirement.field == "other"
    assert refine(student).requirement == student


# ---------- 8. 인용문 바로 뒤의 제외 표지와 다른 집단 (PR #26 리뷰) ----------
# 모델이 인용문을 짧게 자르면 판정에 필요한 말이 인용문 밖으로 빠진다.
# 원문에서 인용문 바로 뒤를 본다.

EXCLUDED_AFTER = "신청 대상: 외국인 유학생 제외"


@pytest.mark.parametrize(
    ("text", "condition"),
    [
        pytest.param(EXCLUDED_AFTER, nat("외국인", expected="FOREIGNER"), id="1a 외국인만 인용"),
        pytest.param(
            EXCLUDED_AFTER, nat("외국인 유학생", expected="FOREIGNER"), id="1b 유학생까지 인용"
        ),
        pytest.param("지원 자격: 대한민국 국적자 제외", nat("대한민국 국적자"), id="1c KOREAN"),
        pytest.param(
            "지원 자격: 외국인 유학생은 지원 불가",
            nat("외국인 유학생", expected="FOREIGNER"),
            id="불가",
        ),
        pytest.param(
            # 첫 마디 안의 제외는 국적 것인지 가리지 않는다. 낮추면 확인 필요가 된다.
            "지원 자격: 대한민국 국적자로서 휴학생 제외",
            nat("대한민국 국적자로서"),
            id="같은 마디의 다른 제외",
        ),
    ],
)
@pytest.mark.parametrize("attached", [False, True], ids=["본문", "첨부"])
def test_nationality_followed_by_an_exclusion_moves_to_other(text, condition, attached):
    source = pdf_source("3001", [text]) if attached else body_source(text)

    output = extract(FakeLlmClient([[condition]]), source)

    assert [item[:4] for item in shape(output)] == [("other", "TEXT", None, True)]


@pytest.mark.parametrize(
    ("text", "quote", "value"),
    [
        pytest.param(
            "지원 자격: 외국인 유학생(교환학생 제외)",
            "외국인 유학생",
            "FOREIGNER",
            id="1d 괄호 단서",
        ),
        pytest.param(
            "지원 자격: 대한민국 국적의 대학교 재학생 ※ 신·편입생 제외",
            "대한민국 국적의 대학교 재학생",
            "KOREAN",
            id="※ 단서",
        ),
        pytest.param(
            "지원 자격: 대한민국 국적자, 휴학생 제외", "대한민국 국적자", "KOREAN", id="쉼표 뒤"
        ),
        pytest.param(
            "지원 자격: 외국인 유학생. 휴학생 제외", "외국인 유학생", "FOREIGNER", id="다음 문장"
        ),
    ],
)
def test_nationality_with_an_exclusion_only_after_the_first_clause_stays(text, quote, value):
    # 붙은 단서와 다음 마디의 제외는 다른 조건(학적 등)을 좁힐 뿐이다.
    output = extract(FakeLlmClient([[nat(quote, expected=value)]]), body_source(text))

    assert shape(output) == [(FIELD, "EQ", value, True, quote)]


@pytest.mark.parametrize(
    "conditions",
    [
        pytest.param(
            [nat("내국인 학생"), nat("외국인 유학생", "IN", ["FOREIGNER"])], id="2a IN 값 하나"
        ),
        pytest.param(
            [
                nat("내국인 학생"),
                nat("내국인 학생 및 외국인 유학생", "IN", ["KOREAN", "FOREIGNER"]),
            ],
            id="2b IN 두 값",
        ),
        pytest.param([nat("내국인 학생")], id="2d 한쪽만 냄"),
        pytest.param(
            [nat("내국인 학생"), nat("외국인 유학생", expected="FOREIGNER")], id="2e EQ 둘"
        ),
        pytest.param(
            [nat("외국인 유학생", expected="FOREIGNER"), nat("내국인 학생")], id="2e 순서 반대"
        ),
    ],
)
def test_both_groups_admitted_leave_no_nationality_value_condition(conditions):
    output = extract(FakeLlmClient([conditions]), body_source(BOTH_BODY))

    assert [item for item in shape(output) if item[0] == FIELD] == []
    assert output.requirements_complete is True


@pytest.mark.parametrize(
    ("text", "quote", "value"),
    [
        pytest.param(BOTH_BODY, "내국인 학생", "KOREAN", id="및"),
        pytest.param(
            "모집 대상: 대한민국 국적자와 외국인 유학생", "대한민국 국적", "KOREAN", id="와"
        ),
        pytest.param(
            "모집 대상: 외국인 유학생 및 내국인 학생", "외국인 유학생", "FOREIGNER", id="유학생 및"
        ),
        pytest.param(
            "모집 대상: 외국인 유학생 및 내국인 학생", "외국인", "FOREIGNER", id="외국인만 인용"
        ),
        pytest.param(
            "Eligibility: Korean nationals and international students",
            "Korean nationals",
            "KOREAN",
            id="영문",
        ),
    ],
)
def test_nationality_followed_by_another_group_moves_to_other(text, quote, value):
    output = extract(FakeLlmClient([[nat(quote, expected=value)]]), body_source(text))

    assert [item[:4] for item in shape(output)] == [("other", "TEXT", None, True)]


def test_another_group_mentioned_later_in_a_note_does_not_lower_nationality():
    # 다른 집단이 바로 뒤가 아니라 붙은 단서 안에 나온다. 이 장학금의 대상은 내국인이다.
    text = "지원 자격: 대한민국 국적의 재학생(교환학생과 외국인 유학생은 별도 선발)"
    quote = "대한민국 국적의 재학생"

    output = extract(FakeLlmClient([[nat(quote)]]), body_source(text))

    assert shape(output) == [(FIELD, "EQ", "KOREAN", True, quote)]


def test_foreigner_written_as_in_next_to_a_korean_in_another_sentence_lowers_both():
    # 2-B(바로 뒤의 다른 집단)가 걸리지 않는 모양. IN을 EQ로 펴야 공고 단위 규칙이 본다.
    text = "모집 대상: 내국인 학생. 외국인 유학생도 지원 가능"
    llm = FakeLlmClient([[nat("내국인 학생"), nat("외국인 유학생", "IN", ["FOREIGNER"])]])

    output = extract(llm, body_source(text))

    assert [item for item in shape(output) if item[0] == FIELD] == []


def test_single_value_nationality_in_is_kept_as_that_value():
    output = extract(
        FakeLlmClient([[nat("외국인 유학생", "IN", ["FOREIGNER"])]]), body_source(BODY)
    )

    assert shape(output) == [(FIELD, "EQ", "FOREIGNER", True, "외국인 유학생")]


@pytest.mark.parametrize(
    ("condition", "required"),
    [
        pytest.param(
            nat("외국인 유학생 우대", "IN", ["FOREIGNER"], required=False),
            False,
            id="우대는 펴지 않음",
        ),
        pytest.param(nat("외국인 유학생", "IN", ["FOREIGNER", "OTHER"]), True, id="계약 밖 값"),
    ],
)
def test_nationality_in_that_is_not_expanded_becomes_other_text(condition, required):
    output = extract(FakeLlmClient([[condition]]), body_source(BODY))

    assert [item[:4] for item in shape(output)] == [("other", "TEXT", None, required)]


def test_refine_group_lowers_a_remaining_nationality_value_seen_with_the_other_before():
    foreigner = requirement("외국인 유학생", "FOREIGNER", True, "국적 조건")
    optional = requirement("외국인 유학생 우대", "FOREIGNER", False, "국적 우대")

    both = refine_group([foreigner, optional], nationality_values=frozenset(BACKEND_VALUES))
    one = refine_group([foreigner, optional], nationality_values=frozenset({"FOREIGNER"}))

    assert [(r.field, r.operator, r.required) for r in both.requirements] == [
        ("other", "TEXT", True),
        (FIELD, "EQ", False),
    ]
    assert one.requirements == [foreigner, optional]
