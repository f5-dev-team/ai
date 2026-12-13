"""조건 추출기: LLM 출력 → 검증 → 인용문 대조 → AnalysisOutput. 가짜 LLM만 쓴다."""

import json
import logging
import time
from datetime import date

import pytest

from src.service.modules.document_analysis import extractor as extractor_module
from src.service.modules.document_analysis.analyzer import AnalysisOutput
from src.service.modules.document_analysis.contract_validator import validate_requirements
from src.service.modules.document_analysis.extractor import (
    CALL_TIMEOUT_SECONDS,
    HARD_STOP_SECONDS,
    NEW_CALL_CUTOFF_SECONDS,
    PROMPT_VERSION,
    RETRY_WAIT_SECONDS,
    SCHEMA_NAME,
    ConditionExtractionError,
    ConditionExtractor,
    build_json_schema,
    load_prompt,
)
from src.service.modules.document_analysis.llm import LlmErrorKind
from src.service.modules.document_analysis.period import ApplicationPeriod
from src.service.modules.document_analysis.schemas import Requirement, SourceLocation
from src.service.modules.document_analysis.sources import SkippedDocument, SkipReason
from tests.fakes import FakeClock
from tests.llm_fakes import FakeLlmClient, answer, cond, llm_error
from tests.source_fakes import body_source, hwp_source, make_input, pdf_source

BODY = (
    "지원 자격: 3학년 이상 재학생으로서 직전 학기 평점 4.5 만점 기준 3.5 이상인 자. "
    "2026년 2학기 학자금 지원구간 8구간 이하. 휴학생은 복학 예정자에 한함."
)
PDF_PAGES = [
    "장학생 선발 공고\n지원 자격\n3학년 이상",
    "여학생\n간호학과 또는 물리치료학과",
    "경주시에 1년 이상 주민등록이",
    "되어 있는 자",
]
LOGGER = "src.service.modules.document_analysis.extractor"

GRADE = cond("3학년 이상", "grade", "GTE", 3, description="3학년 이상")
GPA = cond(
    "직전 학기 평점 4.5 만점 기준 3.5 이상",
    "previousSemesterGpa",
    "GTE",
    3.5,
    scale=4.5,
    description="직전 학기 평점 3.5 이상",
)


def make_extractor(llm: FakeLlmClient, clock: FakeClock | None = None, **options):
    clock = clock or FakeClock()
    options.setdefault("sleep", clock.advance)
    return ConditionExtractor(llm, clock=clock, **options)


def body_input(text: str = BODY, **options):
    return make_input(body_source(text), **options)


def test_conditions_are_converted_to_requirements():
    llm = FakeLlmClient([[GRADE, GPA]])

    output = make_extractor(llm)(body_input())

    assert output == AnalysisOutput(
        requirements_complete=True,
        requirements=[
            Requirement(
                field="grade",
                operator="GTE",
                expected_value=3,
                gpa_scale=None,
                required=True,
                description="3학년 이상",
                source_quote="3학년 이상",
                source_location=None,
                priority=2,
            ),
            Requirement(
                field="previousSemesterGpa",
                operator="GTE",
                expected_value=3.5,
                gpa_scale=4.5,
                required=True,
                description="직전 학기 평점 3.5 이상",
                source_quote="직전 학기 평점 4.5 만점 기준 3.5 이상",
                source_location=None,
                priority=2,
            ),
        ],
    )


# ---------- priority: 후처리가 끝난 조건에 등급을 붙인다 ----------

PRIORITY_BODY = (
    "지원 자격: 3학년 이상 재학생. 국가유공자 본인 또는 자녀. "
    "봉사활동 실적 우수자 우대. 타 장학금 수혜자 제외."
)


def test_each_requirement_gets_a_priority_grade(caplog):
    llm = FakeLlmClient(
        [
            [
                GRADE,
                cond("국가유공자 본인 또는 자녀", description="국가유공자 본인 또는 자녀"),
                cond("봉사활동 실적 우수자 우대", required=False, description="봉사활동 우수자"),
                cond("타 장학금 수혜자 제외", description="타 장학금 수혜자는 지원할 수 없다"),
            ]
        ]
    )

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(PRIORITY_BODY))

    assert [(r.source_quote, r.priority) for r in output.requirements] == [
        ("3학년 이상", 2),
        ("국가유공자 본인 또는 자녀", 1),
        ("봉사활동 실적 우수자 우대", 3),
        ("타 장학금 수혜자 제외", 2),
    ]
    assert validate_requirements(output.requirements, True, set()).rejected == []
    # 로그에는 등급별 개수만 남는다.
    assert "priority=1:1,2:2,3:1,null:0" in caplog.text
    assert "국가유공자" not in caplog.text


def test_priority_follows_required_after_postprocessing():
    # LLM이 필수로 낸 우대 조건은 후처리가 required를 false로 낮춘다. 등급은 그 뒤의 값으로 정한다.
    llm = FakeLlmClient([[cond("봉사활동 실적 우수자 우대", description="봉사활동 실적 우수자")]])

    output = make_extractor(llm)(body_input(PRIORITY_BODY))

    assert [(r.required, r.priority) for r in output.requirements] == [(False, 3)]


def test_same_input_gets_the_same_priorities_every_run():
    conditions = [
        GRADE,
        cond("국가유공자 본인 또는 자녀", description="국가유공자 본인 또는 자녀"),
    ]

    def run() -> list[int | None]:
        output = make_extractor(FakeLlmClient([conditions]))(body_input(PRIORITY_BODY))
        return [requirement.priority for requirement in output.requirements]

    assert [run() for _ in range(3)] == [[2, 1]] * 3


def test_duplicates_are_still_removed_before_priority_is_assigned():
    duplicate = cond("국가유공자 본인 또는 자녀", description="국가유공자 본인 또는 자녀")
    llm = FakeLlmClient([[duplicate, duplicate]])

    output = make_extractor(llm)(body_input(PRIORITY_BODY))

    assert [r.priority for r in output.requirements] == [1]


def test_priority_is_not_asked_from_the_llm():
    # 등급은 코드가 정한다. LLM에는 묻지 않으므로 프롬프트와 조건 스키마에 priority가 없다.
    # (프롬프트 버전은 신청 기간 절을 더하면서 v4가 됐다. 버전 확인은 test_extraction_prompt.py)
    condition = build_json_schema()["properties"]["conditions"]["items"]

    assert "priority" not in condition["properties"]
    assert "priority" not in load_prompt()


def test_llm_receives_prompt_unit_text_and_strict_schema():
    llm = FakeLlmClient()

    make_extractor(llm)(body_input())

    (call,) = llm.calls
    assert call.system == load_prompt()
    assert call.user == BODY
    assert call.schema_name == SCHEMA_NAME
    assert call.json_schema == build_json_schema()
    assert call.timeout == CALL_TIMEOUT_SECONDS


def test_no_conditions_is_complete_and_empty():
    output = make_extractor(FakeLlmClient([[]]))(body_input())

    assert output == AnalysisOutput(requirements_complete=True, requirements=[])


def test_source_location_follows_where_the_quote_was_found():
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [[GRADE]],
            "장학생 선발 공고": [
                [
                    cond("여학생", "gender", "EQ", "FEMALE"),
                    cond(
                        "경주시에 1년 이상 주민등록이 되어 있는 자",
                        "residenceAddress",
                        "EQ",
                        "경주시",
                    ),
                ]
            ],
            "한글 문서": [[cond("학과장이 추천한 자", "other", "TEXT")]],
        }
    )
    analysis_input = make_input(
        body_source(BODY),
        pdf_source("3001", PDF_PAGES),
        hwp_source("3002", "한글 문서\n학과장이 추천한 자"),
    )

    output = make_extractor(llm)(analysis_input)

    assert [(r.field, r.source_location) for r in output.requirements] == [
        ("grade", None),
        ("gender", SourceLocation(document_id="3001", page=2, section=None)),
        ("residenceAddress", SourceLocation(document_id="3001", page=None, section=None)),
        ("other", SourceLocation(document_id="3002", page=None, section=None)),
    ]
    assert output.requirements_complete is True


def test_source_quote_is_returned_with_normalized_whitespace():
    llm = FakeLlmClient([[cond("지원 자격\n3학년   이상", "grade", "GTE", 3)]])

    output = make_extractor(llm)(make_input(pdf_source("3001", PDF_PAGES)))

    assert output.requirements[0].source_quote == "지원 자격 3학년 이상"
    assert output.requirements[0].source_location == SourceLocation(
        document_id="3001", page=1, section=None
    )


def test_quote_is_checked_against_its_own_source_only():
    # "여학생"은 PDF에만 있다. 본문 호출이 이 인용문을 돌려주면 빠진다.
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [[cond("여학생", "gender", "EQ", "FEMALE")]],
            "장학생 선발 공고": [[]],
        }
    )

    output = make_extractor(llm)(make_input(body_source(BODY), pdf_source("3001", PDF_PAGES)))

    assert output == AnalysisOutput(requirements_complete=False, requirements=[])


@pytest.mark.parametrize(
    "bad_item",
    [
        pytest.param(
            cond("직전 학기 평점 3.0 이상", "previousSemesterGpa", "GTE", 3.0), id="없는 인용문"
        ),
        pytest.param(cond("", "grade", "GTE", 3), id="빈 인용문"),
        pytest.param(cond("  \n ", "grade", "GTE", 3), id="공백뿐인 인용문"),
        pytest.param({k: v for k, v in GRADE.items() if k != "required"}, id="키 빠짐"),
        pytest.param({**GRADE, "confidence": 0.9}, id="모르는 키"),
        pytest.param({**GRADE, "required": "true"}, id="required가 문자열"),
        pytest.param({**GRADE, "expectedValue": True}, id="expectedValue가 boolean"),
        pytest.param({**GRADE, "expectedValue": [3, "4"]}, id="배열 타입 섞임"),
        pytest.param({**GRADE, "sourceQuote": None}, id="인용문 null"),
        pytest.param({**GRADE, "expected_value": 3}, id="snake_case 키"),
        pytest.param("3학년 이상", id="객체가 아님"),
        pytest.param(None, id="null 원소"),
    ],
)
def test_bad_condition_is_dropped_and_the_rest_is_kept_incomplete(bad_item):
    llm = FakeLlmClient([[bad_item, GPA]])

    output = make_extractor(llm)(body_input())

    assert [r.field for r in output.requirements] == ["previousSemesterGpa"]
    assert output.requirements_complete is False


@pytest.mark.parametrize("description", ["", "  \n\t "], ids=["빈 문자열", "공백뿐"])
def test_blank_description_is_dropped_with_its_own_reason(description, caplog):
    llm = FakeLlmClient([[{**GRADE, "description": description}, GPA]])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input())

    assert [r.field for r in output.requirements] == ["previousSemesterGpa"]
    assert output.requirements_complete is False
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "extracted=2 kept=1 dropped=1" in logs
    assert "reasons=description_empty:1" in logs


def test_blank_description_copy_does_not_push_out_the_valid_duplicate():
    # PR #13 리뷰: 빈 설명 사본이 먼저 와도 정상 사본이 남아야 한다.
    llm = FakeLlmClient([[{**GRADE, "description": " "}, GRADE]])

    output = make_extractor(llm)(body_input())
    checked = validate_requirements(output.requirements, output.requirements_complete, set())

    assert [(r.field, r.description) for r in output.requirements] == [("grade", "3학년 이상")]
    assert checked.rejected == []
    # 빈 사본은 빠진 조건으로 센다.
    assert output.requirements_complete is False


def test_skipped_attachment_makes_result_incomplete():
    skipped = (SkippedDocument("3001", SkipReason.DOWNLOAD_FAILED, "404"),)

    output = make_extractor(FakeLlmClient([[GRADE]]))(body_input(skipped=skipped))

    assert [r.field for r in output.requirements] == ["grade"]
    assert output.requirements_complete is False


def test_always_incomplete_overrides_a_clean_result():
    extractor = make_extractor(FakeLlmClient([[GRADE, GPA]]), always_incomplete=True)

    output = extractor(body_input())

    assert [r.field for r in output.requirements] == ["grade", "previousSemesterGpa"]
    assert output.requirements_complete is False


def test_failed_call_drops_only_that_source():
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [[GRADE]],
            "장학생 선발 공고": [llm_error(LlmErrorKind.TIMEOUT)],
        }
    )

    output = make_extractor(llm)(make_input(body_source(BODY), pdf_source("3001", PDF_PAGES)))

    assert [r.field for r in output.requirements] == ["grade"]
    assert output.requirements_complete is False


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param(llm_error(LlmErrorKind.TIMEOUT), id="timeout"),
        pytest.param(llm_error(LlmErrorKind.BAD_REQUEST, 400), id="400"),
        pytest.param(llm_error(LlmErrorKind.NOT_CONFIGURED), id="키 없음"),
        pytest.param(llm_error(LlmErrorKind.TRUNCATED), id="잘림"),
        pytest.param(llm_error(LlmErrorKind.REFUSAL), id="거부"),
        pytest.param(RuntimeError("공고 본문이 섞인 메시지"), id="예상 못 한 예외"),
        pytest.param("JSON이 아님", id="JSON 아님"),
        pytest.param('{"conditions": {"field": "grade"}}', id="conditions가 배열이 아님"),
        pytest.param("[]", id="객체가 아님"),
    ],
)
def test_every_call_failed_raises_without_retry(outcome):
    llm = FakeLlmClient([outcome])

    with pytest.raises(ConditionExtractionError):
        make_extractor(llm)(make_input(body_source(BODY), pdf_source("3001", PDF_PAGES)))

    assert len(llm.calls) == 2  # 출처마다 한 번. 재시도하지 않는 오류다.


def test_error_raised_for_total_failure_does_not_carry_text():
    llm = FakeLlmClient([RuntimeError("공고 본문이 섞인 메시지")])

    with pytest.raises(ConditionExtractionError) as raised:
        make_extractor(llm)(body_input())

    assert "공고 본문" not in str(raised.value)


@pytest.mark.parametrize(
    ("kind", "status"),
    [
        (LlmErrorKind.RATE_LIMIT, 429),
        (LlmErrorKind.SERVER, 503),
        (LlmErrorKind.CONNECTION, None),
    ],
)
def test_retryable_error_is_retried_once_and_can_succeed(kind, status):
    clock = FakeClock()
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(seconds)

    llm = FakeLlmClient([llm_error(kind, status), [GRADE]])

    output = make_extractor(llm, clock, sleep=sleep)(body_input())

    assert len(llm.calls) == 2
    assert sleeps == [RETRY_WAIT_SECONDS]
    assert output == AnalysisOutput(
        requirements_complete=True,
        requirements=[
            Requirement(
                field="grade",
                operator="GTE",
                expected_value=3,
                required=True,
                description="3학년 이상",
                source_quote="3학년 이상",
                priority=2,
            )
        ],
    )


def test_retry_happens_only_once():
    llm = FakeLlmClient([llm_error(LlmErrorKind.RATE_LIMIT, 429)])  # 계속 429

    with pytest.raises(ConditionExtractionError):
        make_extractor(llm)(body_input())

    assert len(llm.calls) == 2


def test_second_failure_drops_only_that_source():
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [[GRADE]],
            "장학생 선발 공고": [llm_error(LlmErrorKind.SERVER, 500)],
        }
    )

    output = make_extractor(llm)(make_input(body_source(BODY), pdf_source("3001", PDF_PAGES)))

    assert len(llm.calls) == 3  # 본문 1번, PDF 2번
    assert [r.field for r in output.requirements] == ["grade"]
    assert output.requirements_complete is False


def test_retry_timeout_is_cut_to_the_remaining_budget():
    clock = FakeClock()
    # 첫 호출이 60초 걸린 뒤 429. 1초 쉬고 다시 부르면 경과 61초다.
    llm = FakeLlmClient(
        [llm_error(LlmErrorKind.RATE_LIMIT, 429), [GRADE]],
        on_call=lambda call: clock.advance(60) if len(llm.calls) == 1 else None,
    )

    output = make_extractor(llm, clock)(body_input(started_at=clock()))

    assert [call.timeout for call in llm.calls] == [
        CALL_TIMEOUT_SECONDS,
        HARD_STOP_SECONDS - 60 - RETRY_WAIT_SECONDS,
    ]
    assert output.requirements_complete is True


def test_call_timeout_shrinks_as_the_analysis_gets_older():
    clock = FakeClock()
    started_at = clock()
    clock.advance(70)  # 입력을 읽는 데 70초를 쓴 경우
    llm = FakeLlmClient([[GRADE]])

    make_extractor(llm, clock)(body_input(started_at=started_at))

    assert [call.timeout for call in llm.calls] == [HARD_STOP_SECONDS - 70]


def test_no_retry_after_the_cutoff():
    clock = FakeClock()
    llm = FakeLlmClient(
        [llm_error(LlmErrorKind.RATE_LIMIT, 429), [GRADE]],
        on_call=lambda call: clock.advance(NEW_CALL_CUTOFF_SECONDS),
    )

    with pytest.raises(ConditionExtractionError):
        make_extractor(llm, clock)(body_input(started_at=clock()))

    assert len(llm.calls) == 1


def test_no_new_call_after_the_cutoff_and_partial_result_is_incomplete():
    clock = FakeClock()
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [[GRADE]],
            "장학생 선발 공고": [[cond("여학생", "gender", "EQ", "FEMALE")]],
        },
        on_call=lambda call: clock.advance(NEW_CALL_CUTOFF_SECONDS + 5),
    )
    analysis_input = make_input(
        body_source(BODY), pdf_source("3001", PDF_PAGES), started_at=clock()
    )

    # 호출을 한 번에 하나씩 보내 순서를 고정한다. 본문 호출이 85초를 쓴다.
    output = make_extractor(llm, clock, max_concurrency=1)(analysis_input)

    assert [call.user for call in llm.calls] == [BODY]
    assert [r.field for r in output.requirements] == ["grade"]
    assert output.requirements_complete is False


def test_nothing_attempted_after_the_cutoff_completes_empty_instead_of_failing():
    clock = FakeClock()
    started_at = clock()
    clock.advance(NEW_CALL_CUTOFF_SECONDS)
    llm = FakeLlmClient([[GRADE]])

    output = make_extractor(llm, clock)(body_input(started_at=started_at))

    assert llm.calls == []
    assert output == AnalysisOutput(requirements_complete=False, requirements=[])


def test_requirements_follow_source_order_even_when_a_later_call_returns_first():
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [[GRADE]],
            "장학생 선발 공고": [[cond("여학생", "gender", "EQ", "FEMALE")]],
        },
        # 본문 호출이 늦게 끝나게 한다.
        on_call=lambda call: time.sleep(0.05) if "지원 자격:" in call.user else None,
    )

    extractor = ConditionExtractor(llm)  # 실제 시계
    output = extractor(
        make_input(body_source(BODY), pdf_source("3001", PDF_PAGES), started_at=time.monotonic())
    )

    assert [r.field for r in output.requirements] == ["grade", "gender"]


@pytest.mark.parametrize(
    ("item", "expected_value"),
    [
        pytest.param(cond("3학년 이상", "grade", "GTE", 3.0), 3, id="grade 3.0 → 3"),
        pytest.param(cond("3학년 이상", "grade", "IN", [3.0, 4.0]), [3, 4], id="grade 배열"),
        pytest.param(cond("3학년 이상", "age", "LTE", 29.0), 29, id="age"),
        pytest.param(
            cond("봉사시간 40시간 이상", "volunteerHours", "GTE", 40.0), 40, id="volunteerHours"
        ),
        pytest.param(
            cond("학자금 지원구간 8구간 이하", "incomeBracket", "LTE", 8.0),
            8,
            id="incomeBracket 8.0",
        ),
        pytest.param(
            cond("학자금 지원구간 8구간 이하", "incomeBracket", "LTE", "8"), 8, id='LTE "8" → 8'
        ),
        pytest.param(
            cond("학자금 지원구간 8구간 이하", "incomeBracket", "GTE", "08"), 8, id='GTE "08" → 8'
        ),
    ],
)
def test_value_notation_is_fixed_to_the_contract_form(item, expected_value):
    # 봉사 조건은 인용문에 "봉사"가 있어야 봉사 시간으로 남는다(postprocess의 not_volunteer 규칙).
    output = make_extractor(FakeLlmClient([[item]]))(body_input(BODY + " 봉사시간 40시간 이상."))

    (requirement,) = output.requirements
    assert requirement.expected_value == expected_value
    values = expected_value if isinstance(expected_value, list) else [expected_value]
    actual = requirement.expected_value
    actual_values = actual if isinstance(actual, list) else [actual]
    assert [type(value) for value in actual_values] == [type(value) for value in values]
    assert type(actual) is type(expected_value)
    # 고친 값은 Backend 계약 규칙을 통과한다.
    assert validate_requirements(output.requirements, True, set()).rejected == []


@pytest.mark.parametrize(
    ("item", "expected_value"),
    [
        pytest.param(
            cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "previousSemesterGpa", "GTE", 3.0),
            3.0,
            id="학점 3.0은 그대로",
        ),
        pytest.param(cond("3학년 이상", "grade", "GTE", 3.5), 3.5, id="정수가 아닌 값은 그대로"),
        pytest.param(
            cond("학자금 지원구간 8구간 이하", "incomeBracket", "EQ", "8"),
            "8",
            id='EQ "8"은 문자열',
        ),
        pytest.param(
            cond("학자금 지원구간 8구간 이하", "incomeBracket", "IN", ["1", "2"]),
            ["1", "2"],
            id="IN 숫자 문자열 배열",
        ),
        pytest.param(
            cond("학자금 지원구간 8구간 이하", "incomeBracket", "LTE", "나"), "나", id='LTE "나"'
        ),
        pytest.param(
            cond("학자금 지원구간 8구간 이하", "incomeBracket", "LTE", "8구간"),
            "8구간",
            id='"8구간"',
        ),
        pytest.param(
            cond("학자금 지원구간 8구간 이하", "incomeBracket", "LTE", " 8"), " 8", id="공백 섞임"
        ),
        pytest.param(cond("3학년 이상", "grade", "GTE", "3"), "3", id='grade "3"은 건드리지 않음'),
    ],
)
def test_other_values_are_left_as_they_are(item, expected_value):
    output = make_extractor(FakeLlmClient([[item]]))(body_input())

    (requirement,) = output.requirements
    assert requirement.expected_value == expected_value
    assert type(requirement.expected_value) is type(expected_value)


def test_income_bracket_that_cannot_become_a_number_is_left_to_the_contract_validator():
    item = cond("학자금 지원구간 8구간 이하", "incomeBracket", "LTE", "나")

    output = make_extractor(FakeLlmClient([[item, GRADE]]))(body_input())
    checked = validate_requirements(output.requirements, output.requirements_complete, set())

    assert output.requirements_complete is True  # 추출기는 빼지 않는다
    assert [(r.field, r.reason) for r in checked.rejected] == [("incomeBracket", "expected_value")]
    assert [r.field for r in checked.requirements] == ["grade"]
    assert checked.requirements_complete is False


def test_expected_value_types_are_plain_list_and_str():
    llm = FakeLlmClient([[cond("재학생", "enrollmentStatus", "IN", ["ENROLLED", "ON_LEAVE"])]])

    output = make_extractor(llm)(body_input())

    value = output.requirements[0].expected_value
    assert type(value) is list
    assert [type(element) for element in value] == [str, str]


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("직전 학기 평점 3. 5 이상", "previousSemesterGpa"),
        ("전체 평점 4. 5 만점 기준 3.5 이상", "cumulativeGpa"),
    ],
)
def test_broken_decimal_in_gpa_quote_is_downgraded_to_text(text, field):
    llm = FakeLlmClient([[cond(text, field, "GTE", 3.5, scale=4.5)]])

    output = make_extractor(llm)(body_input(f"지원 자격: {text}인 자"))

    (requirement,) = output.requirements
    assert (requirement.operator, requirement.expected_value, requirement.gpa_scale) == (
        "TEXT",
        None,
        None,
    )
    assert requirement.source_quote == text
    # 빼지 않고 낮춘 것이라 "빠진 조건"이 아니다.
    assert output.requirements_complete is True
    assert validate_requirements(output.requirements, True, set()).rejected == []


def test_numbered_list_before_a_normal_decimal_is_not_downgraded():
    text = "1. 3.5 이상(4.5 만점)"
    llm = FakeLlmClient([[cond(text, "cumulativeGpa", "GTE", 3.5, scale=4.5)]])

    output = make_extractor(llm)(body_input(f"성적 기준 {text}"))

    (requirement,) = output.requirements
    assert (requirement.operator, requirement.expected_value, requirement.gpa_scale) == (
        "GTE",
        3.5,
        4.5,
    )


def test_broken_decimal_rule_applies_to_gpa_fields_only():
    text = "봉사 3. 5 시간 이상"
    llm = FakeLlmClient([[cond(text, "volunteerHours", "GTE", 5)]])

    output = make_extractor(llm)(body_input(text))

    assert (output.requirements[0].operator, output.requirements[0].expected_value) == ("GTE", 5)


AGE_TEXT = "2003년 1월 1일 이후 출생자로서 고등학교 졸업 후 5년이 지나지 않은 자"


@pytest.mark.parametrize(
    "item",
    [
        pytest.param(cond(AGE_TEXT, "age", "GTE", None), id="GTE 값 없음"),
        pytest.param(cond(AGE_TEXT, "age", "LTE", None), id="LTE 값 없음"),
        pytest.param(cond(AGE_TEXT, "grade", "EQ", None), id="EQ 값 없음"),
        pytest.param(cond(AGE_TEXT, "enrollmentStatus", "EQ", None), id="문자열 field 값 없음"),
        pytest.param(cond(AGE_TEXT, "grade", "IN", None), id="IN 값 없음"),
        pytest.param(cond(AGE_TEXT, "grade", "IN", []), id="IN 빈 배열"),
        pytest.param(cond(AGE_TEXT, "age", "GTE", 0), id="나이 0"),
        pytest.param(cond(AGE_TEXT, "age", "LTE", -1), id="나이 음수"),
        pytest.param(cond(AGE_TEXT, "grade", "EQ", 0), id="학년 0"),
        pytest.param(cond(AGE_TEXT, "grade", "IN", [0, 1]), id="학년 배열에 0"),
        pytest.param(cond(AGE_TEXT, "cumulativeGpa", "GTE", 0.0, scale=4.5), id="학점 0.0"),
        pytest.param(cond(AGE_TEXT, "previousSemesterGpa", "GTE", 0), id="직전 학기 학점 0"),
        pytest.param(cond(AGE_TEXT, "volunteerHours", "GTE", 0), id="봉사 시간 0"),
        pytest.param(cond(AGE_TEXT, "incomeBracket", "LTE", -1), id="소득 구간 음수"),
    ],
)
def test_value_operator_without_a_usable_value_is_downgraded_to_text(item):
    # 값으로 옮기지 못한 조건이다. 빼지 않고 문장을 남겨 확인 필요 조건으로 낸다.
    # 후처리는 끈다. 인용문에 "봉사"가 없는 volunteerHours를 other로 바꾸는 규칙이 따로 있다.
    llm = FakeLlmClient([[item, GRADE]])

    output = make_extractor(llm, refine=False)(body_input(f"지원 자격: {AGE_TEXT}. 3학년 이상"))
    checked = validate_requirements(output.requirements, output.requirements_complete, set())

    downgraded = output.requirements[0]
    assert (downgraded.field, downgraded.operator) == (item["field"], "TEXT")
    assert (downgraded.expected_value, downgraded.gpa_scale) == (None, None)
    assert (downgraded.source_quote, downgraded.required) == (AGE_TEXT, True)
    assert output.requirements_complete is True  # 낮춘 것은 빠진 조건이 아니다
    assert checked.rejected == []
    assert checked.requirements_complete is True
    assert [r.field for r in checked.requirements] == [item["field"], "grade"]


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        pytest.param(cond(AGE_TEXT, "incomeBracket", "EQ", 0), ("EQ", 0), id="소득 0구간"),
        pytest.param(cond(AGE_TEXT, "age", "LTE", 29), ("LTE", 29), id="나이 29"),
        pytest.param(cond(AGE_TEXT, "grade", "IN", [2, 3]), ("IN", [2, 3]), id="학년 배열"),
        pytest.param(
            cond(AGE_TEXT, "previousSemesterGpa", "GTE", 0.5), ("GTE", 0.5), id="학점 0.5"
        ),
        pytest.param(
            cond(AGE_TEXT, "enrollmentStatus", "EQ", "ENROLLED"), ("EQ", "ENROLLED"), id="문자열 값"
        ),
    ],
)
def test_value_operator_with_a_usable_value_is_kept(item, expected):
    llm = FakeLlmClient([[item]])

    output = make_extractor(llm, refine=False)(body_input(f"지원 자격: {AGE_TEXT}"))

    (requirement,) = output.requirements
    assert (requirement.operator, requirement.expected_value) == expected


GUARDIAN_TEXT = "만 14세 미만 아동의 경우에는 법정대리인의 서명이 필요합니다"


@pytest.mark.parametrize("limit", [13, 14, 18, 18.0])
def test_maximum_age_of_eighteen_or_less_is_downgraded_to_text(limit):
    # 서류 안내 문장의 나이가 최대 나이 조건으로 나오면 대학생이 모두 탈락한다.
    llm = FakeLlmClient([[cond(GUARDIAN_TEXT, "age", "LTE", limit), GRADE]])

    output = make_extractor(llm, refine=False)(body_input(f"{GUARDIAN_TEXT}. 3학년 이상"))
    checked = validate_requirements(output.requirements, output.requirements_complete, set())

    downgraded = output.requirements[0]
    assert (downgraded.field, downgraded.operator) == ("age", "TEXT")
    assert downgraded.expected_value is None
    assert (downgraded.source_quote, downgraded.required) == (GUARDIAN_TEXT, True)
    assert output.requirements_complete is True
    assert checked.rejected == []
    assert [r.field for r in checked.requirements] == ["age", "grade"]


@pytest.mark.parametrize(
    ("field", "operator", "value"),
    [
        pytest.param("age", "LTE", 19, id="최대 나이 19"),
        pytest.param("age", "LTE", 39, id="최대 나이 39"),
        pytest.param("age", "GTE", 18, id="최소 나이 18"),
        pytest.param("age", "EQ", 18, id="나이 EQ 18"),
        pytest.param("volunteerHours", "LTE", 18, id="다른 field의 LTE 18"),
        pytest.param("grade", "LTE", 2, id="학년 LTE 2"),
    ],
)
def test_only_a_maximum_age_of_eighteen_or_less_is_downgraded(field, operator, value):
    llm = FakeLlmClient([[cond(GUARDIAN_TEXT, field, operator, value)]])

    output = make_extractor(llm, refine=False)(body_input(GUARDIAN_TEXT))

    (requirement,) = output.requirements
    assert (requirement.operator, requirement.expected_value) == (operator, value)


def test_value_downgrade_is_counted_in_the_log(caplog):
    llm = FakeLlmClient([[cond(AGE_TEXT, "age", "GTE", 0), GRADE]])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        make_extractor(llm)(body_input(f"지원 자격: {AGE_TEXT}. 3학년 이상"))

    done = next(r.getMessage() for r in caplog.records if "조건 추출 완료" in r.getMessage())
    assert " downgraded=1 " in done
    assert " dropped=0 " in done


@pytest.mark.parametrize(
    "item",
    [
        pytest.param(cond("재학생", "incomeBracket", "TEXT", "기초생활수급자"), id="문자열 값"),
        pytest.param(cond("재학생", "other", "TEXT", ["ENROLLED", "ON_LEAVE"]), id="배열 값"),
        pytest.param(
            cond(
                "직전 학기 평점 4.5 만점 기준 3.5 이상",
                "previousSemesterGpa",
                "TEXT",
                3.5,
                scale=4.5,
            ),
            id="값과 gpaScale",
        ),
        pytest.param(
            cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "cumulativeGpa", "TEXT", scale=4.5),
            id="gpaScale만",
        ),
    ],
)
def test_text_condition_values_are_cleared_instead_of_losing_the_condition(item):
    # 그대로 두면 계약 6-3·6-4 위반으로 검증기가 조건을 뺀다.
    assert validate_requirements([item], True, set()).rejected != []

    output = make_extractor(FakeLlmClient([[item]]))(body_input())
    checked = validate_requirements(output.requirements, output.requirements_complete, set())

    (requirement,) = output.requirements
    assert (requirement.field, requirement.operator) == (item["field"], "TEXT")
    assert (requirement.expected_value, requirement.gpa_scale) == (None, None)
    assert requirement.source_quote == item["sourceQuote"]
    # 값을 지운 것이지 조건을 뺀 것이 아니다.
    assert output.requirements_complete is True
    assert checked.rejected == []
    assert checked.requirements_complete is True


GPA_WITHOUT_SCALE = "직전학기 성적 평점 3.0점 이상인 자"


def test_gpa_scale_that_is_not_in_the_quote_is_cleared_and_the_condition_is_kept(caplog):
    # 12/5 실제 실행(v2): 만점 표기가 없는 구절에 모델이 gpaScale 4.5를 붙였다.
    llm = FakeLlmClient([[cond(GPA_WITHOUT_SCALE, "previousSemesterGpa", "GTE", 3.0, scale=4.5)]])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(f"지원 자격: {GPA_WITHOUT_SCALE}"))

    (requirement,) = output.requirements
    assert (requirement.operator, requirement.expected_value) == ("GTE", 3.0)
    assert requirement.gpa_scale is None
    # 값 하나를 지운 것이지 조건을 뺀 것이 아니다.
    assert output.requirements_complete is True
    assert validate_requirements(output.requirements, True, set()).rejected == []
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "extracted=1 kept=1 dropped=0 downgraded=0 textCleared=0 gpaScaleCleared=1" in logs
    assert "textCleared=0 gpaScaleCleared=1 deduped=0 complete=True" in logs


@pytest.mark.parametrize(
    ("text", "scale"),
    [
        pytest.param("직전 학기 평점 4.5 만점 기준 3.5 이상", 4.5, id="4.5 만점"),
        pytest.param("직전 학기 평점 4.50 만점 기준 3.5 이상", 4.5, id="4.50 만점은 4.5와 같은 수"),
        pytest.param("전체 평점 4.3 만점 기준 3.3 이상", 4.3, id="4.3 만점"),
        pytest.param("평점 3.5 이상(4.5만점)", 4.5, id="붙여 쓴 만점"),
    ],
)
def test_gpa_scale_written_in_the_quote_is_kept(text, scale, caplog):
    llm = FakeLlmClient([[cond(text, "previousSemesterGpa", "GTE", 3.3, scale=scale)]])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(f"지원 자격: {text}인 자"))

    assert output.requirements[0].gpa_scale == scale
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "gpaScaleCleared=0 deduped=0" in logs


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("평점 14.5점 만점 기준 3.5 이상", id="14.5 안의 4.5"),
        pytest.param("평점 4.55 만점 기준 3.5 이상", id="4.55 안의 4.5"),
    ],
)
def test_gpa_scale_is_compared_as_a_number_not_as_text(text):
    llm = FakeLlmClient([[cond(text, "cumulativeGpa", "GTE", 3.5, scale=4.5)]])

    output = make_extractor(llm)(body_input(text))

    assert output.requirements[0].gpa_scale is None


def test_cleared_text_values_are_counted_in_the_log_separately_from_dropped(caplog):
    llm = FakeLlmClient(
        [
            [
                cond("재학생", "enrollmentStatus", "TEXT", "ENROLLED"),
                cond("휴학생은 복학 예정자에 한함", "enrollmentStatus", "TEXT"),  # 이미 null
                GRADE,
            ]
        ]
    )

    with caplog.at_level(logging.INFO, logger=LOGGER):
        make_extractor(llm)(body_input())

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "extracted=3 kept=3 dropped=0 downgraded=0 textCleared=1 gpaScaleCleared=0" in logs
    assert "dropped=0 downgraded=0 textCleared=1 gpaScaleCleared=0 deduped=0 complete=True" in logs


def test_same_condition_from_body_and_attachment_keeps_the_body_one():
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [[GRADE, cond("휴학생은 복학 예정자에 한함", "enrollmentStatus")]],
            "장학생 선발 공고": [
                [
                    # PDF 1쪽에도 "3학년 이상"이 그대로 있다.
                    cond("3학년 이상", "grade", "GTE", 3),
                    cond("여학생", "gender", "EQ", "FEMALE"),
                ]
            ],
        }
    )

    output = make_extractor(llm)(make_input(body_source(BODY), pdf_source("3001", PDF_PAGES)))

    assert [(r.field, r.source_quote, r.source_location) for r in output.requirements] == [
        ("grade", "3학년 이상", None),
        ("enrollmentStatus", "휴학생은 복학 예정자에 한함", None),
        ("gender", "여학생", SourceLocation(document_id="3001", page=2, section=None)),
    ]
    # 중복 제거는 "빠진 조건"으로 세지 않는다.
    assert output.requirements_complete is True


def test_same_grade_value_with_a_different_quote_keeps_only_the_body_one():
    # 학년·학적·성별의 값 조건은 Backend가 값만 비교한다. 인용문이 달라도 같은 조건이다.
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [[GRADE]],
            "장학생 선발 공고": [[cond("지원 자격 3학년 이상", "grade", "GTE", 3)]],
        }
    )

    output = make_extractor(llm)(make_input(body_source(BODY), pdf_source("3001", PDF_PAGES)))

    assert [(r.source_quote, r.source_location) for r in output.requirements] == [
        ("3학년 이상", None),
    ]
    # 중복 제거는 "빠진 조건"으로 세지 않는다.
    assert output.requirements_complete is True


QUALIFIED = (
    "지원 자격: 2026년 1학기 학자금 지원구간 8구간 이하. 2026년 2학기 학자금 지원구간 8구간 이하. "
    "경주시에 1년 이상 주민등록이 되어 있는 자. 경주시에 2년 이상 주민등록이 되어 있는 자."
)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(
            cond("2026년 1학기 학자금 지원구간 8구간 이하", "incomeBracket", "LTE", 8),
            cond("2026년 2학기 학자금 지원구간 8구간 이하", "incomeBracket", "LTE", 8),
            id="소득 구간 학기가 다름",
        ),
        pytest.param(
            cond("경주시에 1년 이상 주민등록이 되어 있는 자", "residenceAddress", "EQ", "경주시"),
            cond("경주시에 2년 이상 주민등록이 되어 있는 자", "residenceAddress", "EQ", "경주시"),
            id="거주 기간이 다름",
        ),
    ],
)
def test_conditions_that_differ_only_by_a_qualifier_in_the_quote_are_both_kept(first, second):
    # PR #13 리뷰: 연도·학기·거주 기간은 값에 담기지 않고 인용문에만 있다.
    output = make_extractor(FakeLlmClient([[first, second]]))(body_input(QUALIFIED))

    assert [r.source_quote for r in output.requirements] == [
        first["sourceQuote"],
        second["sourceQuote"],
    ]
    assert output.requirements_complete is True


@pytest.mark.parametrize(
    ("first", "second", "kept"),
    [
        pytest.param(
            cond("재학생", "enrollmentStatus", "IN", ["ENROLLED", "ON_LEAVE"]),
            cond("재학생", "enrollmentStatus", "IN", ["ON_LEAVE", "ENROLLED"]),
            1,
            id="배열 순서만 다름",
        ),
        pytest.param(cond("재학생"), cond("재학생"), 1, id="TEXT, 인용문 같음"),
        pytest.param(cond("재학생"), cond("휴학생"), 2, id="TEXT, 인용문 다름"),
        pytest.param(
            cond("3학년 이상", "grade", "GTE", 3),
            cond("재학생", "grade", "GTE", 3),
            2,
            id="구조 같음, 인용문 다름",
        ),
        # 값·operator가 다른 경우는 공고 단위 후처리(refine_group)가 건드리지 않는 조건으로 본다.
        # 학년은 값이 다르면 둘 다 TEXT가 되어 아래 "후처리가 낮춘 조건" 테스트로 간다.
        pytest.param(
            cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "cumulativeGpa", "GTE", 3.5, scale=4.5),
            cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "cumulativeGpa", "GTE", 3.0, scale=4.5),
            2,
            id="값 다름",
        ),
        pytest.param(
            cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "cumulativeGpa", "GTE", 3.5, scale=4.5),
            cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "cumulativeGpa", "EQ", 3.5, scale=4.5),
            2,
            id="operator 다름",
        ),
        pytest.param(
            cond("3학년 이상", "grade", "GTE", 3),
            cond("3학년 이상", "grade", "GTE", 3, required=False),
            2,
            id="required 다름",
        ),
        pytest.param(
            cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "cumulativeGpa", "GTE", 3.5, scale=4.5),
            cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "cumulativeGpa", "GTE", 3.5),
            2,
            id="gpaScale 다름",
        ),
        pytest.param(
            # 필수면 함께 만족할 수 없는 값이라 후처리가 둘 다 TEXT로 낮춘다. 우대로 둔다.
            cond("3학년 이상", "incomeBracket", "EQ", 3, required=False),
            cond("3학년 이상", "incomeBracket", "EQ", "3", required=False),
            2,
            id='3과 "3"은 다른 값',
        ),
    ],
)
def test_duplicate_rule(first, second, kept):
    output = make_extractor(FakeLlmClient([[first, second]]))(body_input())

    assert len(output.requirements) == kept
    assert output.requirements[0].source_quote == first["sourceQuote"]


# ---------- 공고 단위 후처리는 중복 제거보다 먼저 한다 ----------


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(
            cond("3학년 이상", "grade", "GTE", 3),
            cond("3학년 이상", "grade", "GTE", 4),
            id="학년 값이 다름",
        ),
        pytest.param(
            cond("3학년 이상", "grade", "IN", [1, 2]),
            cond("3학년 이상", "grade", "GTE", 3),
            id="함께 만족하는 학년이 없음",
        ),
        pytest.param(
            cond("3학년 이상", "incomeBracket", "EQ", 3),
            cond("3학년 이상", "incomeBracket", "EQ", "3"),
            id="함께 만족하는 소득 구간이 없음",
        ),
    ],
)
def test_conditions_lowered_by_the_group_rule_with_the_same_quote_are_kept_once(first, second):
    # 둘 다 TEXT가 되면 값이 없어져 구조와 인용문이 같다. 중복 제거가 하나만 남긴다.
    output = make_extractor(FakeLlmClient([[first, second]]))(body_input())

    (requirement,) = output.requirements
    assert (requirement.operator, requirement.expected_value) == ("TEXT", None)
    assert requirement.required is True
    assert requirement.source_quote == "3학년 이상"
    assert output.requirements_complete is True


def test_malformed_value_does_not_lower_a_valid_condition_and_is_left_to_the_contract_validator():
    # PR #24 리뷰: 글자로 온 경계값("39")은 계약 검사가 거른다. 공고 단위 후처리가 이 조건 때문에
    # 정상 조건까지 TEXT로 낮추면 둘 다 계약을 통과해 requirementsComplete가 true로 남는다.
    conditions = [cond("3학년 이상", "age", "GTE", 30), cond("재학생", "age", "LTE", "39")]

    output = make_extractor(FakeLlmClient([conditions]))(body_input())
    checked = validate_requirements(output.requirements, output.requirements_complete, set())

    assert [(r.field, r.reason) for r in checked.rejected] == [("age", "expected_value")]
    assert [(r.operator, r.expected_value) for r in checked.requirements] == [("GTE", 30)]
    assert checked.requirements_complete is False


def test_conditions_lowered_by_the_group_rule_keep_their_own_quotes():
    # 12/12 운영 33번: 대상 집단별 학년 기준이 필수 값 조건 여러 개로 나뉘어 전원 부적격이 됐다.
    conditions = [
        cond("3학년 이상", "grade", "GTE", 3, description="일반대 3학년 이상"),
        cond("재학생", "grade", "GTE", 1, description="전문대 1학년 이상"),
        GPA,
    ]

    output = make_extractor(FakeLlmClient([conditions]))(body_input())

    grades = [item for item in output.requirements if item.field == "grade"]
    assert [(item.operator, item.expected_value, item.required) for item in grades] == [
        ("TEXT", None, True),
        ("TEXT", None, True),
    ]
    assert [item.source_quote for item in grades] == ["3학년 이상", "재학생"]
    assert [item.description for item in grades] == ["일반대 3학년 이상", "전문대 1학년 이상"]
    # 다른 field의 조건은 그대로다.
    (gpa,) = [item for item in output.requirements if item.field != "grade"]
    assert (gpa.operator, gpa.expected_value) == ("GTE", 3.5)
    assert output.requirements_complete is True


# ---------- 중복 제거: 학년·학적·성별의 값 조건은 출처가 다르면 인용문이 달라도 합친다 ----------

TARGET_BODY = "모집 대상: 3학년 이상 재학생 / 여학생 / 평점 4.5 만점 기준 3.5 이상"
TARGET_PDF = (
    "선발 기준: 3학년부터 지원 가능, 현재 재학 중인 자, 여자 대학생, 4.5 만점 기준 3.5 이상"
)
TARGET_HWP = "제출 안내: 3학년, 4학년 대상"
PDF_LOCATION = SourceLocation(document_id="3001", page=1, section=None)


def run_two_sources(body_conditions, pdf_conditions, *, body_first=True, **options):
    llm = FakeLlmClient(by_marker={"모집 대상:": [body_conditions], "선발 기준:": [pdf_conditions]})
    sources = [body_source(TARGET_BODY), pdf_source("3001", [TARGET_PDF])]
    if not body_first:
        sources.reverse()
    return make_extractor(llm, **options)(make_input(*sources))


@pytest.mark.parametrize(
    ("body_condition", "pdf_condition"),
    [
        pytest.param(
            cond("3학년 이상", "grade", "GTE", 3),
            cond("3학년부터 지원 가능", "grade", "GTE", 3),
            id="grade",
        ),
        pytest.param(
            cond("재학생", "enrollmentStatus", "EQ", "ENROLLED"),
            cond("현재 재학 중인 자", "enrollmentStatus", "EQ", "ENROLLED"),
            id="enrollmentStatus",
        ),
        pytest.param(
            cond("여학생", "gender", "EQ", "FEMALE"),
            cond("여자 대학생", "gender", "EQ", "FEMALE"),
            id="gender",
        ),
    ],
)
@pytest.mark.parametrize("body_first", [True, False], ids=["본문 먼저", "첨부 먼저"])
def test_same_value_from_body_and_attachment_keeps_the_body_one(
    body_condition, pdf_condition, body_first
):
    output = run_two_sources([body_condition], [pdf_condition], body_first=body_first)

    assert [(r.source_quote, r.source_location) for r in output.requirements] == [
        (body_condition["sourceQuote"], None)
    ]
    assert output.requirements_complete is True
    assert validate_requirements(output.requirements, True, {"3001"}).rejected == []


def test_same_value_from_two_attachments_keeps_the_first_one():
    llm = FakeLlmClient(
        by_marker={
            "선발 기준:": [[cond("3학년부터 지원 가능", "grade", "IN", [3, 4])]],
            "제출 안내:": [[cond("3학년, 4학년 대상", "grade", "IN", [4, 3])]],
        }
    )
    sources = [pdf_source("3001", [TARGET_PDF]), hwp_source("3002", TARGET_HWP)]

    output = make_extractor(llm)(make_input(*sources))

    assert [(r.source_quote, r.source_location) for r in output.requirements] == [
        ("3학년부터 지원 가능", PDF_LOCATION)
    ]


@pytest.mark.parametrize(
    ("first", "second", "from_body"),
    [
        pytest.param(
            cond("3학년 이상", "grade", "GTE", 3),
            cond("3학년 이상 재학생", "grade", "GTE", 3),
            True,
            id="본문 안의 grade",
        ),
        pytest.param(
            cond("재학생", "enrollmentStatus", "EQ", "ENROLLED"),
            cond("3학년 이상 재학생", "enrollmentStatus", "EQ", "ENROLLED"),
            True,
            id="본문 안의 enrollmentStatus",
        ),
        pytest.param(
            cond("여자 대학생", "gender", "EQ", "FEMALE"),
            cond("현재 재학 중인 자, 여자 대학생", "gender", "EQ", "FEMALE"),
            False,
            id="첨부 안의 gender",
        ),
    ],
)
def test_same_value_with_a_different_quote_in_one_source_is_kept_twice(first, second, from_body):
    # 한 문서 안에서 인용문이 다르면 대상 집단·학기 같은 단서가 다른 조건일 수 있다.
    conditions = [first, second]
    body, attachment = (conditions, []) if from_body else ([], conditions)

    output = run_two_sources(body, attachment, refine=False)

    assert [r.source_quote for r in output.requirements] == [
        first["sourceQuote"],
        second["sourceQuote"],
    ]


@pytest.mark.parametrize("body_first", [True, False], ids=["본문 먼저", "첨부 먼저"])
def test_every_same_value_from_the_attachment_is_merged_into_the_body_ones(body_first):
    # 본문의 두 조건은 서로 합치지 않는다. 첨부의 두 조건은 본문에 같은 값이 있어서 모두 빠진다.
    output = run_two_sources(
        [cond("3학년 이상", "grade", "GTE", 3), cond("3학년 이상 재학생", "grade", "GTE", 3)],
        [
            cond("3학년부터 지원 가능", "grade", "GTE", 3),
            cond("3학년부터 지원 가능, 현재 재학 중인 자", "grade", "GTE", 3),
        ],
        body_first=body_first,
        refine=False,
    )

    assert [(r.source_quote, r.source_location) for r in output.requirements] == [
        ("3학년 이상", None),
        ("3학년 이상 재학생", None),
    ]


def test_same_grade_value_with_a_different_required_is_kept_from_both_sources():
    output = run_two_sources(
        [cond("3학년 이상", "grade", "GTE", 3)],
        [cond("3학년부터 지원 가능", "grade", "GTE", 3, required=False)],
    )

    assert [(r.source_quote, r.required) for r in output.requirements] == [
        ("3학년 이상", True),
        ("3학년부터 지원 가능", False),
    ]


def test_same_gpa_value_with_a_different_quote_is_kept_from_both_sources():
    # 학점·소득·거주지 같은 다른 field는 학기·기간 단서가 인용문에만 있어서 인용문까지 본다.
    output = run_two_sources(
        [cond("평점 4.5 만점 기준 3.5 이상", "cumulativeGpa", "GTE", 3.5, scale=4.5)],
        [cond("4.5 만점 기준 3.5 이상", "cumulativeGpa", "GTE", 3.5, scale=4.5)],
    )

    assert [(r.source_quote, r.source_location) for r in output.requirements] == [
        ("평점 4.5 만점 기준 3.5 이상", None),
        ("4.5 만점 기준 3.5 이상", PDF_LOCATION),
    ]


@pytest.mark.parametrize(
    ("body_condition", "pdf_condition"),
    [
        pytest.param(
            cond("3학년 이상", "grade", "GTE", 3),
            cond("3학년부터 지원 가능", "grade", "GTE", 4),
            id="값 다름",
        ),
        pytest.param(
            cond("3학년 이상", "grade", "GTE", 3),
            cond("3학년부터 지원 가능", "grade", "EQ", 3),
            id="operator 다름",
        ),
        pytest.param(
            cond("3학년 이상 재학생", "enrollmentStatus"),
            cond("현재 재학 중인 자", "enrollmentStatus"),
            id="TEXT는 인용문이 내용이다",
        ),
    ],
)
def test_value_only_fields_are_not_merged_when_the_condition_differs(body_condition, pdf_condition):
    output = run_two_sources([body_condition], [pdf_condition], refine=False)

    assert [r.source_quote for r in output.requirements] == [
        body_condition["sourceQuote"],
        pdf_condition["sourceQuote"],
    ]


# ---------- 제외 제목: 제외라는 말이 목록 제목에만 있는 항목 ----------

EXCLUSION_BODY = (
    "□ 지원자격 1) 3학년 이상 재학생 2) 외국인 유학생 "
    "□ 선발제외대상 1) 2026-2학기 현재 휴학생, 초과학기생 2) 재외국민 "
    "□ 제출서류 1) 신청서"
)
LEAVE_QUOTE = "2026-2학기 현재 휴학생, 초과학기생"
EXCLUSION_CONDITIONS = [
    cond("3학년 이상 재학생", "grade", "GTE", 3, description="3학년 이상"),
    cond("외국인 유학생", description="외국인 유학생"),
    cond(LEAVE_QUOTE, "enrollmentStatus", description=LEAVE_QUOTE),
    cond("재외국민", description="재외국민"),
]


def test_item_under_an_exclusion_title_is_described_with_that_title(caplog):
    llm = FakeLlmClient([EXCLUSION_CONDITIONS])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(EXCLUSION_BODY))

    assert [(r.description, r.required, r.priority) for r in output.requirements] == [
        ("3학년 이상", True, 2),
        # 지원자격 아래의 대상 집단은 1등급이다.
        ("외국인 유학생", True, 1),
        (f"선발제외대상: {LEAVE_QUOTE}", True, 2),
        # 제외 제목 아래에서는 대상 집단 낱말이 있어도 1등급으로 올리지 않는다.
        ("선발제외대상: 재외국민", True, 2),
    ]
    assert [r.source_quote for r in output.requirements] == [
        item["sourceQuote"] for item in EXCLUSION_CONDITIONS
    ]
    # 설명만 고친 것이다. 빠진 조건이 아니고 계약에도 맞는다.
    assert output.requirements_complete is True
    assert validate_requirements(output.requirements, True, set()).rejected == []
    # 로그에는 규칙 이름과 개수만 남는다.
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "exclusion_title:2" in logs
    assert "선발제외대상" not in logs
    assert "휴학생" not in logs


def test_exclusion_title_rule_is_part_of_the_postprocess_switch():
    output = make_extractor(FakeLlmClient([EXCLUSION_CONDITIONS]), refine=False)(
        body_input(EXCLUSION_BODY)
    )

    assert [r.description for r in output.requirements] == [
        item["description"] for item in EXCLUSION_CONDITIONS
    ]


def test_value_condition_under_an_exclusion_title_in_an_attachment_becomes_text():
    quote = "전체 평점이 3.0(4.5 기준)에 미달하는 학생"
    source = hwp_source("3001", f"장학생 결격 사유\n○ {quote}\n○ 휴학한 학생")
    llm = FakeLlmClient(
        [[cond(quote, "cumulativeGpa", "LTE", 3.0, scale=4.5, description="평점 3.0 이상")]]
    )

    output = make_extractor(llm)(make_input(source))

    [requirement] = output.requirements
    assert (requirement.operator, requirement.expected_value, requirement.gpa_scale) == (
        "TEXT",
        None,
        None,
    )
    assert requirement.description == f"장학생 결격 사유: {quote}"
    assert output.requirements_complete is True
    assert validate_requirements(output.requirements, True, {"3001"}).rejected == []


def test_item_that_also_appears_under_a_qualification_title_is_left_alone():
    body = "□ 지원자격 - 차상위계층 □ 지원불가 - 차상위계층"
    llm = FakeLlmClient([[cond("차상위계층", "incomeBracket", description="차상위계층")]])

    output = make_extractor(llm)(body_input(body))

    assert [r.description for r in output.requirements] == ["차상위계층"]


def test_each_source_is_checked_against_its_own_titles():
    # 같은 인용문이 본문에서는 지원자격 아래, 첨부에서는 제외 제목 아래에 있다.
    llm = FakeLlmClient(
        by_marker={
            "□ 지원자격": [[cond("졸업예정자", description="졸업예정자")]],
            "2. 제외대상": [[cond("졸업예정자", "enrollmentStatus", description="졸업예정자")]],
        }
    )
    sources = [
        body_source("□ 지원자격 - 졸업예정자"),
        pdf_source("3001", ["2. 제외대상\n가. 졸업예정자"]),
    ]

    output = make_extractor(llm)(make_input(*sources))

    assert [(r.description, r.source_location) for r in output.requirements] == [
        ("졸업예정자", None),
        ("제외대상: 졸업예정자", SourceLocation(document_id="3001", page=1, section=None)),
    ]


def test_exclusion_item_is_kept_next_to_the_same_quote_from_the_body():
    # 본문의 "재학생"은 자격이고 첨부의 "재학생"은 제외 대상이다. 첨부의 값 조건은 제외 제목 규칙이
    # TEXT로 낮추므로 구조와 인용문이 본문 것과 같아진다. 뜻이 반대라 하나로 합치지 않는다.
    llm = FakeLlmClient(
        by_marker={
            "□ 지원자격": [[cond("재학생", "enrollmentStatus", description="재학생이어야 한다")]],
            "2. 제외대상": [
                [cond("재학생", "enrollmentStatus", "EQ", "ENROLLED", description="재학생")]
            ],
        }
    )
    sources = [
        body_source("□ 지원자격 - 재학생"),
        pdf_source("3001", ["2. 제외대상\n가. 재학생"]),
    ]

    output = make_extractor(llm)(make_input(*sources))

    assert [(r.operator, r.description, r.source_location) for r in output.requirements] == [
        ("TEXT", "재학생이어야 한다", None),
        ("TEXT", "제외대상: 재학생", SourceLocation(document_id="3001", page=1, section=None)),
    ]


def test_exclusion_item_described_in_a_sentence_is_kept_too():
    # 모델이 설명을 이미 부정문으로 쓰면 제목을 붙이지 않는다. 그때도 제외 조건으로 알아본다.
    llm = FakeLlmClient(
        by_marker={
            "□ 지원자격": [[cond("재학생", "enrollmentStatus", description="재학생이어야 한다")]],
            "2. 제외대상": [
                [
                    cond(
                        "재학생",
                        "enrollmentStatus",
                        "EQ",
                        "ENROLLED",
                        description="재학생은 지원할 수 없다",
                    )
                ]
            ],
        }
    )
    sources = [
        body_source("□ 지원자격 - 재학생"),
        pdf_source("3001", ["2. 제외대상\n가. 재학생"]),
    ]

    output = make_extractor(llm)(make_input(*sources))

    assert [r.description for r in output.requirements] == [
        "재학생이어야 한다",
        "재학생은 지원할 수 없다",
    ]


def test_same_exclusion_item_in_the_body_and_an_attachment_is_still_merged():
    # 둘 다 제외 조건이면 같은 조건의 사본이다. 본문 것 하나만 남긴다.
    llm = FakeLlmClient(
        by_marker={
            "□ 선발제외대상": [[cond("휴학생", "enrollmentStatus", description="휴학생")]],
            "2. 제외대상": [[cond("휴학생", "enrollmentStatus", description="휴학생")]],
        }
    )
    sources = [
        body_source("□ 선발제외대상 - 휴학생"),
        pdf_source("3001", ["2. 제외대상\n가. 휴학생"]),
    ]

    output = make_extractor(llm)(make_input(*sources))

    assert [(r.description, r.source_location) for r in output.requirements] == [
        ("선발제외대상: 휴학생", None)
    ]


RULE_EXAMPLES = [
    cond("3학년 이상", "grade", "GTE", 3),
    cond("재학생", "enrollmentStatus", "EQ", "ENROLLED"),
    cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "previousSemesterGpa", "GTE", 3.5, scale=4.5),
    cond("전체 평점 4.3 만점 기준 3.3 이상", "cumulativeGpa", "GTE", 3.3, scale=4.3),
    cond("재학생 및 휴학생", "enrollmentStatus", "IN", ["ENROLLED", "ON_LEAVE"]),
    cond("휴학생은 복학 예정자에 한함", "enrollmentStatus", "TEXT"),
    cond("졸업예정자", "enrollmentStatus", "TEXT"),
    cond("여학생", "gender", "EQ", "FEMALE"),
    cond("2026년 3월 1일 기준 만 29세 이하", "age", "LTE", 29),
    cond("봉사활동 40시간 이상", "volunteerHours", "GTE", 40),
    cond("간호학과 또는 물리치료학과", "department", "IN", ["간호학과", "물리치료학과"]),
    cond("2026년 2학기 학자금 지원구간 8구간 이하", "incomeBracket", "LTE", 8),
    cond("2026년 2학기 1·2구간", "incomeBracket", "IN", [1, 2]),
    cond("2027년 1학기 가 또는 나 그룹", "incomeBracket", "IN", ["가", "나"]),
    cond("2027년 1학기 나 그룹 이하", "incomeBracket", "TEXT"),
    cond("기초생활수급자", "incomeBracket", "TEXT"),
    cond("학자금 지원구간 4구간 이하 또는 차상위계층", "other", "TEXT"),
    cond("경주시에 2년 이상 주민등록이 되어 있는 자", "residenceAddress", "EQ", "경상북도 경주시"),
    cond("직전 학기 평점 3. 5 이상", "previousSemesterGpa", "GTE", 3.5, scale=4.5),
    cond("타 장학금 수혜자 제외", "other", "TEXT", required=True),
    cond("저소득층 우대", "other", "TEXT", required=False),
]


def test_prompt_rule_examples_pass_the_backend_contract():
    text = " / ".join(item["sourceQuote"] for item in RULE_EXAMPLES)
    llm = FakeLlmClient([RULE_EXAMPLES])

    output = make_extractor(llm)(make_input(pdf_source("3001", [text])))
    checked = validate_requirements(output.requirements, output.requirements_complete, {"3001"})

    assert len(output.requirements) == len(RULE_EXAMPLES)
    assert checked.rejected == []
    assert checked.requirements_complete is True
    assert all(
        r.source_location == SourceLocation(document_id="3001", page=1, section=None)
        for r in checked.requirements
    )


def test_logs_have_counts_and_tokens_but_no_notice_text(caplog):
    secret_description = "설명에만 있는 비밀 문구"
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [
                [
                    cond("3학년 이상", "grade", "GTE", 3, description=secret_description),
                    cond("원문에 없는 인용문", "other", "TEXT"),
                    {"sourceQuote": "3학년 이상"},
                ]
            ],
            "장학생 선발 공고": [RuntimeError("예외 메시지에 섞인 여학생 본문")],
        }
    )

    with caplog.at_level(logging.INFO, logger=LOGGER):
        make_extractor(llm)(make_input(body_source(BODY), pdf_source("3001", PDF_PAGES)))

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert f"inputTokens={len(BODY)}" in logs
    assert "outputTokens=" in logs
    assert "documentId=- part=1/1 attempt=1" in logs
    assert "extracted=3 kept=1 dropped=2" in logs
    assert "reasons=quote_not_found:1,schema:1" in logs
    assert "LLM 호출 실패 documentId=3001 part=1/1 attempt=1 kind=unexpected" in logs
    assert "errorType=RuntimeError" in logs
    assert f"model=fake-model effort=none promptVersion={PROMPT_VERSION}" in logs
    assert "units=2 failed=1 notStarted=0 extracted=3 kept=1 dropped=2" in logs
    assert "complete=False" in logs
    for text in ("3학년 이상", "원문에 없는", "여학생", "지원 자격", secret_description):
        assert text not in logs


def test_failure_log_has_kind_and_status(caplog):
    llm = FakeLlmClient([llm_error(LlmErrorKind.RATE_LIMIT, 429), [GRADE]])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        make_extractor(llm)(body_input())

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "kind=rate_limit status=429 errorType=FakeError" in logs
    assert "willRetry=True" in logs
    assert "attempt=2" in logs


def test_skipped_call_is_logged(caplog):
    clock = FakeClock()
    started_at = clock()
    clock.advance(NEW_CALL_CUTOFF_SECONDS + 1.5)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        make_extractor(FakeLlmClient(), clock)(body_input(started_at=started_at))

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "LLM 호출 생략 documentId=- part=1/1 attempt=1 reason=time_budget" in logs
    assert "elapsedSeconds=81.500" in logs
    assert "notStarted=1" in logs


NOISY_BODY = BODY + " 제출 서류: 재학증명서 1부 제출. 국가근로 참여 중인 재학생은 선발 제외."
NOISE = cond("재학증명서 1부 제출", "other", "TEXT", description="재학증명서를 낸다")
FLIPPED_EXCLUSION = cond(
    "국가근로 참여 중인 재학생은 선발 제외",
    "enrollmentStatus",
    "EQ",
    "ENROLLED",
    description="국가근로 참여 중인 재학생이어야 한다",
)


def test_postprocess_drops_noise_without_making_the_result_incomplete():
    # 자격 조건이 아닌 문장을 뺀 것은 "놓친 조건"이 아니다. requirementsComplete는 그대로 true다.
    llm = FakeLlmClient([[GRADE, NOISE, FLIPPED_EXCLUSION]])

    output = make_extractor(llm)(body_input(NOISY_BODY))

    assert output.requirements_complete is True
    assert [(r.field, r.operator, r.expected_value) for r in output.requirements] == [
        ("grade", "GTE", 3),
        ("enrollmentStatus", "TEXT", None),
    ]
    assert output.requirements[1].description == "국가근로 참여 중인 재학생은 선발 제외"
    assert validate_requirements(output.requirements, True, set()).rejected == []


def test_postprocess_keeps_the_order_of_the_remaining_conditions():
    llm = FakeLlmClient([[FLIPPED_EXCLUSION, NOISE, GRADE]])

    output = make_extractor(llm)(body_input(NOISY_BODY))

    assert [r.field for r in output.requirements] == ["enrollmentStatus", "grade"]


def test_refine_off_keeps_the_llm_output_as_it_was_before_postprocess():
    llm = FakeLlmClient([[GRADE, NOISE, FLIPPED_EXCLUSION]])

    output = make_extractor(llm, refine=False)(body_input(NOISY_BODY))

    assert [(r.field, r.operator, r.expected_value) for r in output.requirements] == [
        ("grade", "GTE", 3),
        ("other", "TEXT", None),
        ("enrollmentStatus", "EQ", "ENROLLED"),
    ]


def test_special_eligibility_items_split_by_the_llm_are_not_merged_by_postprocess():
    # 알려진 한계: 수급·차상위가 필수 조건 두 개로 나가면 Backend에서 모든 학생이 부적격이 된다.
    # 후처리로 합치던 규칙은 인용문의 위치를 보지 않아 다른 자리의 나열과 합칠 수 있어서 껐다
    # (PR #15 리뷰). 지금은 프롬프트의 "나열은 조건 하나로" 규칙에만 맡긴다.
    body = "지원 대상: 기초생활수급자 및 차상위계층"
    llm = FakeLlmClient(
        [
            [
                cond("기초생활수급자", "incomeBracket", "TEXT"),
                cond("차상위계층", "incomeBracket", "TEXT"),
            ]
        ]
    )

    output = make_extractor(llm)(body_input(body))

    assert [(r.field, r.operator, r.required, r.source_quote) for r in output.requirements] == [
        ("incomeBracket", "TEXT", True, "기초생활수급자"),
        ("incomeBracket", "TEXT", True, "차상위계층"),
    ]
    assert output.requirements_complete is True


def test_required_item_is_not_replaced_by_a_preference_list_on_another_page():
    # PR #15 리뷰: 1쪽의 필수 자격 "차상위계층"이 2쪽 우대 나열로 바뀌면서 인용문과 위치가
    # 관계없는 문장의 것이 됐다.
    pages = [
        "지원 자격\n차상위계층",
        "우대 사항\n기초생활수급자 및 차상위계층 우선 선발",
    ]
    llm = FakeLlmClient([[cond("차상위계층", "incomeBracket", "TEXT")]])

    output = make_extractor(llm)(make_input(pdf_source("3001", pages)))

    (requirement,) = output.requirements
    assert (requirement.field, requirement.operator, requirement.required) == (
        "incomeBracket",
        "TEXT",
        True,
    )
    assert requirement.source_quote == "차상위계층"
    assert requirement.source_location == SourceLocation(document_id="3001", page=1, section=None)


def test_single_item_quote_is_not_stretched_to_part_of_a_list_cut_by_a_page_break():
    # PR #15 리뷰: 나열이 쪽 경계에 걸리면 앞쪽 부분만("기초생활수급자 및 차상위계층") 인용문이
    # 되어 다음 쪽의 "한부모가족"이 사라졌다.
    pages = ["지원 자격\n기초생활수급자 및 차상위계층", "및 한부모가족"]
    llm = FakeLlmClient([[cond("차상위계층", "incomeBracket", "TEXT")]])

    output = make_extractor(llm)(make_input(pdf_source("3001", pages)))

    (requirement,) = output.requirements
    assert requirement.source_quote == "차상위계층"
    assert requirement.field == "incomeBracket"
    assert requirement.source_location == SourceLocation(document_id="3001", page=1, section=None)


def test_postprocess_counts_are_logged_without_notice_text(caplog):
    llm = FakeLlmClient([[GRADE, NOISE, FLIPPED_EXCLUSION]])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        make_extractor(llm)(body_input(NOISY_BODY))

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "extracted=3 kept=2 dropped=0" in logs
    assert "noiseDropped=1 refined=exclusion:1,exclusion_description:1,procedure:1" in logs
    assert "complete=True" in logs
    for text in ("재학증명서", "국가근로", "선발 제외"):
        assert text not in logs


FORM_BODY = (
    BODY + " 지원서 양식: 성 명 / 성 별 / 학 년 (2027년 기준) / 소득 분위 (2026년 2학기)."
    " 전공 무관."
)


def test_form_fragments_are_dropped_as_noise_and_keep_requirements_complete(caplog):
    # 12/13 운영 31·30번: 양식 칸, 연도 괄호, "전공 무관"이 필수 TEXT 조건으로 저장됐다.
    # 자격 조건이 아니므로 빼고, 놓친 조건이 아니므로 requirementsComplete를 낮추지 않는다.
    fragments = [
        cond("성 별", "gender", "TEXT", description="성별"),
        cond("(2027년 기준)", "grade", "TEXT", description="2027년 기준 학년"),
        cond("소득 분위 (2026년 2학기)", "incomeBracket", "TEXT", description="소득 분위"),
        cond("전공 무관", "department", "TEXT", description="전공은 무관하다"),
    ]
    llm = FakeLlmClient([[GRADE, *fragments]])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(FORM_BODY))

    assert [(r.field, r.operator, r.expected_value) for r in output.requirements] == [
        ("grade", "GTE", 3)
    ]
    assert output.requirements_complete is True
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "extracted=5 kept=1 dropped=0" in logs
    assert "noiseDropped=4 refined=form_label:2,no_restriction:1,period_only:1" in logs
    assert "complete=True" in logs


COUNTRY_BODY = "지원 자격: 3학년 이상. 지원 대상 국가: 가나, 네팔, 라오스, 몽골, 베트남, 케냐"
COUNTRY_CONDITIONS = [
    cond(name, "residenceAddress", "EQ", name)
    for name in ("가나", "네팔", "라오스", "몽골", "베트남", "케냐")
]


def test_listed_values_extracted_as_many_eq_conditions_end_up_as_one(caplog):
    # 값이 다른 EQ 필수 조건이 여럿이면 Backend에서 모든 학생이 부적격이 된다.
    llm = FakeLlmClient([[GRADE, *COUNTRY_CONDITIONS]])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(COUNTRY_BODY))

    assert [(r.field, r.operator, r.expected_value) for r in output.requirements] == [
        ("grade", "GTE", 3),
        ("residenceAddress", "TEXT", None),
    ]
    assert output.requirements[1].source_quote == "가나"
    # 합쳐서 줄어든 것은 놓친 조건이 아니다.
    assert output.requirements_complete is True
    assert validate_requirements(output.requirements, True, set()).rejected == []
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "kept=2" in logs
    assert "refined=value_list:6 merged=5" in logs
    assert "deduped=0" in logs
    for text in ("가나", "케냐"):
        assert text not in logs


def test_refine_off_keeps_listed_eq_conditions():
    llm = FakeLlmClient([[GRADE, *COUNTRY_CONDITIONS]])

    output = make_extractor(llm, refine=False)(body_input(COUNTRY_BODY))

    assert [r.operator for r in output.requirements] == ["GTE", *["EQ"] * 6]


# ---------- 신청 기간: LLM은 구절만 고르고, 대조를 통과한 구절에서 코드가 날짜를 읽는다 ----------

PERIOD_QUOTE = "2026. 11. 24.(화) 09:00 ~ 12. 8.(화) 18:00"
PERIOD_BODY = f"지원 자격: 3학년 이상. 신청기간: {PERIOD_QUOTE} 접수방법: 이메일"
PERIOD = ApplicationPeriod(start=date(2026, 11, 24), end=date(2026, 12, 8), text=PERIOD_QUOTE)
ATTACHMENT_QUOTE = "2026년 11월 20일(금) ~ 2026년 12월 4일(금)"
ATTACHMENT_PERIOD = ApplicationPeriod(
    start=date(2026, 11, 20), end=date(2026, 12, 4), text=ATTACHMENT_QUOTE
)
NO_DATE_QUOTE = "예산 소진 시까지 수시 접수"


def body_and_attachment(body_text: str, attachment_text: str, **options):
    """본문과 첨부 하나. 가짜 LLM은 "본문 표식", "첨부 표식"으로 조각을 가린다."""
    return make_input(
        body_source(f"본문 표식 {body_text}"),
        hwp_source("3002", f"첨부 표식 {attachment_text}"),
        **options,
    )


def period_llm(body_quote: object, attachment_quote: object) -> FakeLlmClient:
    return FakeLlmClient(
        by_marker={
            "본문 표식": [answer([], body_quote)],
            "첨부 표식": [answer([], attachment_quote)],
        }
    )


def test_period_quote_from_the_llm_becomes_the_application_period():
    llm = FakeLlmClient([answer([GRADE], PERIOD_QUOTE)])

    output = make_extractor(llm)(body_input(PERIOD_BODY))

    assert output.application_period == PERIOD
    assert [r.field for r in output.requirements] == ["grade"]
    assert output.requirements_complete is True


def test_period_quote_that_is_not_in_the_source_is_discarded(caplog):
    # 모델이 날짜를 고쳐 썼다(12. 8. → 12. 18.). 원문에 없는 구절에서는 날짜를 읽지 않는다.
    llm = FakeLlmClient([answer([GRADE], "2026. 11. 24.(화) 09:00 ~ 12. 18.(화) 18:00")])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(PERIOD_BODY))

    assert output.application_period is None
    # 신청 기간을 못 얻은 것은 조건을 빠짐없이 뽑았는지와 관계없다.
    assert output.requirements_complete is True
    assert [r.field for r in output.requirements] == ["grade"]
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "periodQuote=not_found" in logs
    assert "periodQuotes=0 periodQuotesDropped=1 period=none" in logs


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(
            json.dumps({"conditions": [GRADE]}, ensure_ascii=False), id="키 없음(v3 모양)"
        ),
        pytest.param(answer([GRADE], None), id="null"),
        pytest.param(answer([GRADE], ""), id="빈 문자열"),
        pytest.param(answer([GRADE], " \n "), id="공백뿐"),
        pytest.param(answer([GRADE], 20261124), id="숫자"),
        pytest.param(answer([GRADE], [PERIOD_QUOTE]), id="배열"),
        pytest.param(answer([GRADE], {"text": PERIOD_QUOTE}), id="객체"),
    ],
)
def test_missing_or_non_text_period_quote_means_no_period_and_is_not_a_failure(response, caplog):
    llm = FakeLlmClient([response])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(PERIOD_BODY))

    assert output.application_period is None
    assert output.requirements_complete is True
    assert [r.field for r in output.requirements] == ["grade"]
    assert len(llm.calls) == 1  # 다시 부르지 않는다
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "LLM 호출 실패" not in logs
    assert "periodQuote=none" in logs
    assert "periodQuotes=0 periodQuotesDropped=0 period=none" in logs


def test_body_candidate_is_used_before_an_attachment_candidate():
    analysis_input = body_and_attachment(f"신청기간: {PERIOD_QUOTE}", f"접수: {ATTACHMENT_QUOTE}")

    output = make_extractor(period_llm(PERIOD_QUOTE, ATTACHMENT_QUOTE))(analysis_input)

    assert output.application_period == PERIOD


def test_attachment_candidate_is_used_when_the_body_has_none():
    analysis_input = body_and_attachment("지원 자격 안내", f"접수: {ATTACHMENT_QUOTE}")

    output = make_extractor(period_llm(None, ATTACHMENT_QUOTE))(analysis_input)

    assert output.application_period == ATTACHMENT_PERIOD


def test_first_candidate_with_a_readable_date_wins_over_an_earlier_one_without():
    analysis_input = body_and_attachment(NO_DATE_QUOTE, f"접수: {ATTACHMENT_QUOTE}")

    output = make_extractor(period_llm(NO_DATE_QUOTE, ATTACHMENT_QUOTE))(analysis_input)

    assert output.application_period == ATTACHMENT_PERIOD


def test_without_any_readable_date_the_first_candidate_is_kept_as_text_only():
    analysis_input = body_and_attachment(NO_DATE_QUOTE, "접수 일정은 추후 공지")

    output = make_extractor(period_llm(NO_DATE_QUOTE, "추후 공지"))(analysis_input)

    assert output.application_period == ApplicationPeriod(start=None, end=None, text=NO_DATE_QUOTE)


def test_period_quote_is_checked_against_its_own_source_only():
    # 본문 호출이 첨부에만 있는 구절을 돌려주면 버린다.
    analysis_input = body_and_attachment("지원 자격 안내", f"접수: {ATTACHMENT_QUOTE}")

    output = make_extractor(period_llm(ATTACHMENT_QUOTE, None))(analysis_input)

    assert output.application_period is None


def test_period_text_is_returned_with_normalized_whitespace():
    body = "신청기간:\n2026. 11. 24.(화)   09:00 ~\n12. 8.(화) 18:00"
    llm = FakeLlmClient([answer([], "2026. 11. 24.(화) 09:00 ~\n12. 8.(화) 18:00")])

    output = make_extractor(llm)(body_input(body))

    assert output.application_period == PERIOD


def test_quote_with_several_periods_keeps_the_text_but_no_dates():
    # 1차·2차처럼 날짜가 셋 이상이면 어느 것이 마감인지 정하지 않는다. 원문만 남긴다.
    quote = "1차 2026. 11. 2. ~ 11. 6. / 2차 2026. 12. 1. ~ 12. 4."
    llm = FakeLlmClient([answer([], quote)])

    output = make_extractor(llm)(body_input(f"신청기간: {quote}"))

    assert output.application_period == ApplicationPeriod(start=None, end=None, text=quote)


@pytest.mark.parametrize(
    ("quote", "published", "expected"),
    [
        pytest.param(
            "12. 1. ~ 12. 18.",
            date(2026, 11, 20),
            (date(2026, 12, 1), date(2026, 12, 18)),
            id="게시월 뒤의 달은 게시일의 해",
        ),
        pytest.param(
            "1. 5. ~ 1. 15.",
            date(2026, 12, 20),
            (date(2027, 1, 5), date(2027, 1, 15)),
            id="게시월보다 앞선 달은 다음 해",
        ),
    ],
)
def test_year_comes_from_the_published_date_when_the_quote_has_none(quote, published, expected):
    llm = FakeLlmClient([answer([], quote)])
    analysis_input = body_input(f"신청기간: {quote}", published_date=published)

    period = make_extractor(llm)(analysis_input).application_period

    assert (period.start, period.end, period.text) == (*expected, quote)


def test_without_published_date_the_title_year_counts_only_when_a_weekday_confirms_it():
    title = "2026년 2학기 장학생 선발"

    def run(quote: str) -> ApplicationPeriod:
        llm = FakeLlmClient([answer([], quote)])
        return make_extractor(llm)(
            body_input(f"접수 마감: {quote}", title=title)
        ).application_period

    # 2026-12-18은 금요일이다. 요일이 맞는 해가 하나뿐이라 그 해로 읽는다.
    assert run("12월 18일(금)까지") == ApplicationPeriod(
        start=None, end=date(2026, 12, 18), text="12월 18일(금)까지"
    )
    # 요일이 없으면 연도를 확인할 수 없다. 제목의 연도를 쓰지 않고 원문만 남긴다.
    assert run("12월 18일까지") == ApplicationPeriod(start=None, end=None, text="12월 18일까지")


def test_period_from_one_source_survives_a_failed_call_on_another():
    llm = FakeLlmClient(
        by_marker={
            "본문 표식": [answer([], PERIOD_QUOTE)],
            "첨부 표식": [llm_error(LlmErrorKind.TIMEOUT)],
        }
    )
    analysis_input = body_and_attachment(f"신청기간: {PERIOD_QUOTE}", "첨부 내용")

    output = make_extractor(llm)(analysis_input)

    assert output.application_period == PERIOD
    assert output.requirements_complete is False  # 첨부 조각의 조건을 못 뽑았다


def test_dropped_condition_lowers_complete_but_keeps_the_period():
    llm = FakeLlmClient([answer([cond("원문에 없는 인용문")], PERIOD_QUOTE)])

    output = make_extractor(llm)(body_input(PERIOD_BODY))

    assert output.requirements_complete is False
    assert output.requirements == []
    assert output.application_period == PERIOD


def test_period_quote_is_not_turned_into_a_condition():
    llm = FakeLlmClient([answer([], PERIOD_QUOTE)])

    output = make_extractor(llm)(body_input(PERIOD_BODY))

    assert output.requirements == []
    assert output.requirements_complete is True
    assert output.application_period == PERIOD


def test_period_logs_have_kinds_and_counts_but_no_quote_text(caplog):
    analysis_input = body_and_attachment(f"신청기간: {PERIOD_QUOTE}", "첨부 내용")

    with caplog.at_level(logging.INFO, logger=LOGGER):
        make_extractor(period_llm(PERIOD_QUOTE, "원문에 없는 기간"))(analysis_input)

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "documentId=- part=1/1" in logs and "periodQuote=found" in logs
    assert "periodQuote=not_found" in logs
    assert "periodQuotes=1 periodQuotesDropped=1 period=dates" in logs
    for text in (PERIOD_QUOTE, "11. 24.", "12. 8.", "원문에 없는 기간", "신청기간"):
        assert text not in logs


# ---------- 신청 기간 항목에 적힌 구절인지 확인 (period_label.py) ----------
# 구절이 있는 줄에도 목록의 제목에도 신청·접수·모집·지원·추천이 없으면 신청 기간으로 쓰지 않는다.
# 그런 구절의 원문을 남길지는 KEEP_UNLABELED_PERIOD_TEXT가 정한다. 두 값을 모두 확인한다.

UNLABELED_QUOTE = "2026. 9. 4.(금), 12:00까지"
UNLABELED_BODY = (
    "□ 2026-2학기 근로장학생 '참여 확인서' 제출 (필수) "
    f"1. 제출방법: 온라인 양식 작성 2. 제출기한: {UNLABELED_QUOTE} * 기한 엄수"
)


@pytest.fixture
def keep_unlabeled_text(monkeypatch, request):
    monkeypatch.setattr(extractor_module, "KEEP_UNLABELED_PERIOD_TEXT", request.param)
    return request.param


drop_unlabeled = pytest.mark.parametrize("keep_unlabeled_text", [False], indirect=True)
keep_text_of_unlabeled = pytest.mark.parametrize("keep_unlabeled_text", [True], indirect=True)
either_way = pytest.mark.parametrize("keep_unlabeled_text", [False, True], indirect=True)


@drop_unlabeled
def test_unlabeled_quote_means_no_period(keep_unlabeled_text, caplog):
    llm = FakeLlmClient([answer([GRADE], UNLABELED_QUOTE)])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(f"3학년 이상 {UNLABELED_BODY}"))

    assert output.application_period is None
    # 신청 기간을 쓰지 않은 것은 조건을 빠짐없이 뽑았는지와 관계없다.
    assert output.requirements_complete is True
    assert [r.field for r in output.requirements] == ["grade"]
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "periodQuote=unlabeled" in logs
    assert "periodQuotes=1 periodQuotesDropped=0 period=none periodQuotesUnlabeled=1" in logs
    for text in (UNLABELED_QUOTE, "9. 4.", "제출기한"):
        assert text not in logs


@keep_text_of_unlabeled
def test_unlabeled_quote_keeps_its_text_without_dates(keep_unlabeled_text, caplog):
    llm = FakeLlmClient([answer([], UNLABELED_QUOTE)])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        output = make_extractor(llm)(body_input(UNLABELED_BODY))

    assert output.application_period == ApplicationPeriod(
        start=None, end=None, text=UNLABELED_QUOTE
    )
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "periodQuotes=1 periodQuotesDropped=0 period=text periodQuotesUnlabeled=1" in logs


@either_way
def test_labeled_attachment_quote_is_used_when_the_body_quote_is_unlabeled(keep_unlabeled_text):
    analysis_input = body_and_attachment(UNLABELED_BODY, f"접수: {ATTACHMENT_QUOTE}")

    output = make_extractor(period_llm(UNLABELED_QUOTE, ATTACHMENT_QUOTE))(analysis_input)

    assert output.application_period == ATTACHMENT_PERIOD


@drop_unlabeled
def test_labeled_text_only_quote_is_used_when_the_body_quote_is_unlabeled(keep_unlabeled_text):
    analysis_input = body_and_attachment(UNLABELED_BODY, NO_DATE_QUOTE)

    output = make_extractor(period_llm(UNLABELED_QUOTE, NO_DATE_QUOTE))(analysis_input)

    assert output.application_period == ApplicationPeriod(start=None, end=None, text=NO_DATE_QUOTE)


@keep_text_of_unlabeled
def test_first_quote_in_source_order_is_the_text_when_no_date_is_read(keep_unlabeled_text):
    # 날짜를 낸 구절이 없다. 원문은 출처 순서의 첫 구절(본문)을 남긴다.
    analysis_input = body_and_attachment(UNLABELED_BODY, NO_DATE_QUOTE)

    output = make_extractor(period_llm(UNLABELED_QUOTE, NO_DATE_QUOTE))(analysis_input)

    assert output.application_period == ApplicationPeriod(
        start=None, end=None, text=UNLABELED_QUOTE
    )


@either_way
def test_quote_under_a_labeled_list_title_is_used(keep_unlabeled_text):
    # 구절 앞에는 붙임표뿐이지만 목록의 제목("1) 1차 온라인 접수")에 낱말이 있다.
    body = f"3. 선발 일정 1) 1차 온라인 접수 - {PERIOD_QUOTE} 2) 2차 우편 접수 - 추후 안내"
    llm = FakeLlmClient([answer([], PERIOD_QUOTE)])

    output = make_extractor(llm)(body_input(body))

    assert output.application_period == PERIOD


@either_way
def test_labeled_quote_is_reported_as_found_in_the_logs(keep_unlabeled_text, caplog):
    llm = FakeLlmClient([answer([], PERIOD_QUOTE)])

    with caplog.at_level(logging.INFO, logger=LOGGER):
        make_extractor(llm)(body_input(PERIOD_BODY))

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "periodQuote=found" in logs
    assert "periodQuotes=1 periodQuotesDropped=0 period=dates periodQuotesUnlabeled=0" in logs


def test_llm_schema_asks_for_the_period_quote_after_the_conditions():
    llm = FakeLlmClient()

    make_extractor(llm)(body_input())

    (call,) = llm.calls
    assert list(call.json_schema["properties"]) == ["conditions", "applicationPeriodQuote"]
