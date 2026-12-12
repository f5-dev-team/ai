"""POST/GET /api/ai/document-analyses 가 Backend 계약대로 응답하는지 확인한다.

클라이언트는 Backend처럼 리다이렉트를 따라가지 않는다(follow_redirects=False).
"""

import logging
import re
import time
from contextlib import ExitStack
from datetime import date

import pytest
from fastapi.testclient import TestClient

from src.service.main import create_app
from src.service.modules.document_analysis.analyzer import AnalysisOutput, analyze_placeholder
from src.service.modules.document_analysis.contract_validator import validate_requirements
from src.service.modules.document_analysis.jobs import (
    ANALYSIS_DEADLINE_SECONDS,
    JOB_RETENTION_SECONDS,
)
from src.service.modules.document_analysis.period import ApplicationPeriod
from src.service.modules.document_analysis.schemas import (
    ANALYSIS_ID_PATTERN,
    DocumentAnalysisResult,
    Requirement,
    SourceLocation,
)
from tests.contract_json import NO_PERIOD, assert_same_json, load_fixture
from tests.fakes import WAIT_SECONDS, BlockingAnalysis

URL = "/api/ai/document-analyses"
RESULT_KEYS = {
    "analysisId",
    "scholarshipId",
    "scholarshipVersion",
    "processingStatus",
    "requirementsComplete",
    "requirements",
    "applicationStartAt",
    "applicationEndAt",
    "applicationPeriodText",
}
SECRET_TEXT = "본문-표식-7f3a9c"


@pytest.fixture
def make_client():
    """실행 상태(lifespan 시작)의 앱에 붙은 클라이언트를 만든다. 테스트가 끝나면 앱을 종료한다."""
    with ExitStack() as stack:

        def _make(analyze=analyze_placeholder, clock=time.monotonic) -> TestClient:
            app = create_app(analyze=analyze, clock=clock)
            return stack.enter_context(TestClient(app, follow_redirects=False))

        yield _make


def request_body(**changes) -> dict:
    body = load_fixture("document_analysis_request.json")
    body.update(changes)
    return body


def post_analysis(client: TestClient, body: dict | None = None) -> str:
    response = client.post(URL, json=body or request_body())
    assert response.status_code == 202, response.text
    return response.json()["analysisId"]


def wait_done(client: TestClient, analysis_id: str) -> None:
    """워커가 이 작업을 끝냈다는 신호를 기다린다(고정 sleep 없음)."""
    jobs = client.app.state.analysis_jobs
    assert jobs.wait(analysis_id, WAIT_SECONDS), f"{WAIT_SECONDS}초 안에 끝나지 않음: {analysis_id}"


def get_analysis(client: TestClient, analysis_id: str) -> dict:
    response = client.get(f"{URL}/{analysis_id}")
    assert response.status_code == 200, response.text
    return response.json()


def empty_completed(analysis_id: str) -> dict:
    return {
        "analysisId": analysis_id,
        "scholarshipId": "1001",
        "scholarshipVersion": 2,
        "processingStatus": "COMPLETED",
        "requirementsComplete": False,
        "requirements": [],
        **NO_PERIOD,
    }


# ---------- POST ----------


def test_post_with_backend_request_returns_202_and_two_keys(make_client):
    client = make_client()

    response = client.post(URL, json=load_fixture("document_analysis_request.json"))

    assert response.status_code == 202
    body = response.json()
    assert set(body) == {"analysisId", "processingStatus"}
    assert re.fullmatch(ANALYSIS_ID_PATTERN, body["analysisId"])
    assert body["processingStatus"] in {"QUEUED", "RUNNING", "PROCESSING", "COMPLETED"}


def test_post_with_text_only_request_returns_202(make_client):
    client = make_client()

    response = client.post(URL, json=load_fixture("document_analysis_request_text_only.json"))

    assert response.status_code == 202


def test_post_without_source_text_key_returns_202(make_client):
    body = request_body()
    del body["sourceText"]

    assert make_client().post(URL, json=body).status_code == 202


def test_post_is_not_redirected(make_client):
    response = make_client().post(URL, json=request_body())

    assert response.status_code == 202
    assert "location" not in response.headers


def test_post_returns_before_analysis_finishes(make_client, blocking_analysis):
    client = make_client(analyze=blocking_analysis)

    response = client.post(URL, json=request_body())

    # 분석은 아직 멈춰 있는데 POST 응답은 이미 돌아왔다.
    assert response.status_code == 202
    assert blocking_analysis.started.wait(WAIT_SECONDS)
    assert not blocking_analysis.finished.is_set()


def test_post_still_says_queued_when_analysis_fails_immediately(make_client):
    def fail(request) -> AnalysisOutput:
        raise RuntimeError("즉시 실패")

    client = make_client(analyze=fail)

    response = client.post(URL, json=request_body())
    analysis_id = response.json()["analysisId"]
    wait_done(client, analysis_id)

    assert_same_json(response.json(), {"analysisId": analysis_id, "processingStatus": "QUEUED"})
    assert get_analysis(client, analysis_id)["processingStatus"] == "FAILED"


def test_post_ignores_unknown_request_fields(make_client):
    body = request_body(futureField={"a": 1})
    body["documents"][0]["futureField"] = "x"

    assert make_client().post(URL, json=body).status_code == 202


@pytest.mark.parametrize(
    "body",
    [
        {"scholarshipVersion": 2, "sourceText": "본문", "documents": []},
        {"scholarshipId": "1001", "sourceText": "본문", "documents": []},
        {"scholarshipId": "1001", "scholarshipVersion": 2, "sourceText": "본문"},
        {"scholarshipId": "1001", "scholarshipVersion": 2, "sourceText": None, "documents": []},
        {"scholarshipId": "1001", "scholarshipVersion": 2, "sourceText": "  ", "documents": []},
        {"scholarshipId": "1001", "scholarshipVersion": 2, "documents": []},
        {"scholarshipId": "1001", "scholarshipVersion": "2", "sourceText": "본문", "documents": []},
        {"scholarshipId": "1001", "scholarshipVersion": 2.0, "sourceText": "본문", "documents": []},
        {"scholarshipId": 1001, "scholarshipVersion": 2, "sourceText": "본문", "documents": []},
    ],
    ids=[
        "scholarshipId 없음",
        "scholarshipVersion 없음",
        "documents 없음",
        "본문 null + 첨부 없음",
        "본문 공백 + 첨부 없음",
        "본문 키 없음 + 첨부 없음",
        "version이 문자열",
        "version이 소수",
        "scholarshipId가 숫자",
    ],
)
def test_post_with_invalid_body_returns_422(make_client, body):
    assert make_client().post(URL, json=body).status_code == 422


def test_post_with_broken_json_returns_422(make_client):
    response = make_client().post(
        URL, content=b'{"scholarshipId": ', headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


# ---------- GET ----------


def test_get_after_post_returns_completed_empty_result(make_client):
    client = make_client()
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    assert_same_json(get_analysis(client, analysis_id), empty_completed(analysis_id))


def test_get_has_only_contract_keys_while_running_and_when_completed(
    make_client, blocking_analysis
):
    client = make_client(analyze=blocking_analysis)
    analysis_id = post_analysis(client)
    assert blocking_analysis.started.wait(WAIT_SECONDS)

    assert set(get_analysis(client, analysis_id)) == RESULT_KEYS

    blocking_analysis.release.set()
    wait_done(client, analysis_id)
    assert set(get_analysis(client, analysis_id)) == RESULT_KEYS


def test_get_while_running_returns_nulls(make_client, blocking_analysis):
    client = make_client(analyze=blocking_analysis)
    analysis_id = post_analysis(client)
    assert blocking_analysis.started.wait(WAIT_SECONDS)

    assert_same_json(
        get_analysis(client, analysis_id),
        {
            "analysisId": analysis_id,
            "scholarshipId": "1001",
            "scholarshipVersion": 2,
            "processingStatus": "RUNNING",
            "requirementsComplete": None,
            "requirements": None,
            **NO_PERIOD,
        },
    )


def test_get_after_analysis_exception_returns_failed_with_nulls(make_client):
    def fail(request) -> AnalysisOutput:
        raise RuntimeError("분석 실패")

    client = make_client(analyze=fail)
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    assert_same_json(
        get_analysis(client, analysis_id),
        {
            "analysisId": analysis_id,
            "scholarshipId": "1001",
            "scholarshipVersion": 2,
            "processingStatus": "FAILED",
            "requirementsComplete": None,
            "requirements": None,
            **NO_PERIOD,
        },
    )


def test_get_after_100_seconds_returns_completed_empty_and_ignores_late_result(make_client, clock):
    late_requirement = Requirement(
        field="grade", operator="GTE", expected_value=2, required=True, description="2학년 이상"
    )
    analysis = BlockingAnalysis(
        output=AnalysisOutput(requirements_complete=True, requirements=[late_requirement])
    )
    client = make_client(analyze=analysis, clock=clock)
    try:
        analysis_id = post_analysis(client)
        assert analysis.started.wait(WAIT_SECONDS)

        clock.advance(ANALYSIS_DEADLINE_SECONDS)
        assert_same_json(get_analysis(client, analysis_id), empty_completed(analysis_id))

        # 마감 뒤에 조건 1개짜리 결과가 도착해도 응답은 그대로다.
        analysis.release.set()
        wait_done(client, analysis_id)
        assert_same_json(get_analysis(client, analysis_id), empty_completed(analysis_id))
    finally:
        analysis.release.set()


def test_get_keeps_json_types_of_expected_value(make_client):
    values = [3, 3.5, "3", [1, 2], None]
    # 값마다 Backend 규칙에 맞는 field와 operator를 짝지었다. 규칙을 어긴 조건은 응답에서 빠진다.
    rules = [
        ("grade", "EQ"),
        ("cumulativeGpa", "EQ"),
        ("incomeBracket", "EQ"),
        ("grade", "IN"),
        ("other", "TEXT"),
    ]
    requirements = [
        Requirement(
            field=field, operator=operator, expected_value=value, required=True, description="조건"
        )
        for (field, operator), value in zip(rules, values, strict=True)
    ]
    client = make_client(
        analyze=lambda request: AnalysisOutput(
            requirements_complete=True, requirements=requirements
        )
    )
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    response = client.get(f"{URL}/{analysis_id}")

    # response.json()은 응답 원문을 그대로 파싱하므로 3, 3.5, "3"의 타입이 원문과 같다.
    returned = [requirement["expectedValue"] for requirement in response.json()["requirements"]]
    assert_same_json(returned, values)
    # 원문 글자로도 확인한다: 3이 3.0이나 "3"으로 바뀌지 않았다.
    assert re.search(r'"expectedValue":\s*3\s*[,}]', response.text)
    assert not re.search(r'"expectedValue":\s*3\.0\b', response.text)


def test_get_returns_backend_example_result_unchanged(make_client):
    expected = load_fixture("document_analysis_result_completed.json")
    requirements = [Requirement.model_validate(item) for item in expected["requirements"]]
    client = make_client(
        analyze=lambda request: AnalysisOutput(
            requirements_complete=True, requirements=requirements
        )
    )
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    expected["analysisId"] = analysis_id
    assert_same_json(get_analysis(client, analysis_id), expected)


def test_get_unknown_analysis_id_returns_404(make_client):
    assert make_client().get(f"{URL}/doc-unknown").status_code == 404


# ---------- 계약 검증: 형식이 틀린 분석 결과가 와도 GET은 200이다 ----------


def valid_requirement(description: str = "2학년 이상") -> Requirement:
    return Requirement(
        field="grade", operator="GTE", expected_value=2, required=True, description=description
    )


def unvalidated_requirement(**changes) -> Requirement:
    """검증 없이 만든 스키마 객체. 분석 코드가 model_construct를 쓰면 이런 값이 나올 수 있다."""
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
    return Requirement.model_construct(**values)


def dump(requirement: Requirement) -> dict:
    return requirement.model_dump(mode="json", by_alias=True)


# 검증기가 없던 때의 결과를 주석으로 적었다(2026-12-04 실행 확인).
GARBAGE_REQUIREMENTS = [
    pytest.param({"field": "grade"}, id="키가 빠진 dict (전에는 500)"),
    pytest.param(None, id="None (전에는 500)"),
    pytest.param("조건이 아닌 문자열", id="문자열 (전에는 500)"),
    pytest.param(object(), id="object"),
    pytest.param(valid_requirement(description="조건\ud800"), id="깨진 문자 (전에는 500)"),
    pytest.param(
        Requirement(
            field="grade",
            operator="GTE",
            expected_value=float("nan"),
            required=True,
            description="조건",
        ),
        id="NaN (전에는 null로 바뀌어 나감)",
    ),
    pytest.param(
        Requirement(
            field="cumulativeGpa",
            operator="GTE",
            expected_value=3.5,
            gpa_scale=float("inf"),
            required=True,
            description="조건",
        ),
        id="Infinity gpaScale (전에는 null로 바뀌어 나감)",
    ),
    pytest.param(
        unvalidated_requirement(required="yes", expected_value={"a": 1}),
        id="검증 없이 만든 객체의 타입 오류 (전에는 그대로 나감)",
    ),
    pytest.param(
        unvalidated_requirement(
            source_location=SourceLocation.model_construct(document_id=3001, page=2.5)
        ),
        id="검증 없이 만든 sourceLocation (전에는 그대로 나감)",
    ),
    pytest.param(
        Requirement(
            field="grade", operator="EQ", expected_value="3", required=True, description="조건"
        ),
        id="값 규칙 위반: grade EQ 문자열",
    ),
    pytest.param(
        Requirement(
            field="grade",
            operator="GTE",
            expected_value=2,
            required=True,
            description="조건",
            source_location=SourceLocation(document_id="9999"),
        ),
        id="요청에 없는 documentId",
    ),
]


@pytest.mark.parametrize("garbage", GARBAGE_REQUIREMENTS)
def test_get_returns_200_with_only_valid_requirements_when_analysis_returns_garbage(
    make_client, garbage
):
    kept = [valid_requirement("첫째"), valid_requirement("둘째")]
    client = make_client(
        analyze=lambda request: AnalysisOutput(
            requirements_complete=True, requirements=[kept[0], garbage, kept[1]]
        )
    )
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    body = get_analysis(client, analysis_id)  # 200이 아니면 여기서 실패한다

    assert body["processingStatus"] == "COMPLETED"
    assert body["requirementsComplete"] is False
    assert_same_json(body["requirements"], [dump(kept[0]), dump(kept[1])])
    # 응답 전체가 스키마에 맞고, 나간 조건을 검증기에 다시 넣어도 전부 통과한다.
    DocumentAnalysisResult.model_validate(body)
    assert validate_requirements(body["requirements"], True, {"3001"}).rejected == []


def test_get_returns_200_with_empty_requirements_when_every_requirement_is_garbage(make_client):
    garbage = [param.values[0] for param in GARBAGE_REQUIREMENTS]
    client = make_client(
        analyze=lambda request: AnalysisOutput(requirements_complete=True, requirements=garbage)
    )
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    assert_same_json(get_analysis(client, analysis_id), empty_completed(analysis_id))


@pytest.mark.parametrize(
    "requirements", [None, "조건", {"field": "grade"}], ids=["None", "문자열", "dict"]
)
def test_get_returns_200_failed_when_requirements_of_the_result_is_not_a_list(
    make_client, requirements
):
    client = make_client(
        analyze=lambda request: AnalysisOutput(
            requirements_complete=True, requirements=requirements
        )
    )
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    body = get_analysis(client, analysis_id)

    assert body["processingStatus"] == "FAILED"
    assert body["requirementsComplete"] is None
    assert body["requirements"] is None


def test_rejected_requirement_text_is_never_logged(make_client, caplog):
    secret_quote = "인용문-표식-51c2e8"
    rejected = {
        "field": "grade",
        "operator": "GT",
        "expectedValue": 2,
        "required": True,
        "description": SECRET_TEXT,
        "sourceQuote": secret_quote,
    }
    client = make_client(
        analyze=lambda request: AnalysisOutput(requirements_complete=True, requirements=[rejected])
    )

    with caplog.at_level(logging.DEBUG):
        analysis_id = post_analysis(client)
        wait_done(client, analysis_id)
        get_analysis(client, analysis_id)

    assert "field=grade operator=GT reason=operator" in caplog.text
    assert SECRET_TEXT not in caplog.text
    assert secret_quote not in caplog.text


# ---------- 끝난 작업의 보존 시간 ----------


def test_get_returns_result_until_retention_then_404(make_client, clock):
    client = make_client(clock=clock)
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    clock.advance(JOB_RETENTION_SECONDS - 1)
    assert_same_json(get_analysis(client, analysis_id), empty_completed(analysis_id))

    clock.advance(1)
    assert client.get(f"{URL}/{analysis_id}").status_code == 404


def test_get_still_finds_job_in_progress_after_a_long_time(make_client, blocking_analysis, clock):
    client = make_client(analyze=blocking_analysis, clock=clock)
    analysis_id = post_analysis(client)
    assert blocking_analysis.started.wait(WAIT_SECONDS)

    clock.advance(10_000)
    post_analysis(client)  # 새 작업을 등록하면서 정리가 돌아도 진행 중인 작업은 남는다

    # 404가 아니다. 100초 마감은 지났으므로 빈 결과로 끝난 상태가 조회된다.
    assert_same_json(get_analysis(client, analysis_id), empty_completed(analysis_id))


# ---------- 그 밖 ----------


def test_source_text_is_never_logged(make_client, caplog):
    client = make_client()

    with caplog.at_level(logging.DEBUG):
        analysis_id = post_analysis(client, request_body(sourceText=SECRET_TEXT))
        wait_done(client, analysis_id)
        get_analysis(client, analysis_id)

    assert analysis_id in caplog.text
    assert SECRET_TEXT not in caplog.text


def test_health_still_works(make_client):
    response = make_client().get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_app_shutdown_cancels_queued_job_and_does_not_wait_for_running_one(blocking_analysis):
    app = create_app(analyze=blocking_analysis)

    with TestClient(app, follow_redirects=False) as client:
        first = post_analysis(client)
        assert blocking_analysis.started.wait(WAIT_SECONDS)
        second = post_analysis(client)
        jobs = app.state.analysis_jobs

    # with 블록을 나왔다 = 앱 종료가 끝났다. 그런데 분석은 아직 멈춰 있다.
    assert not blocking_analysis.finished.is_set()

    blocking_analysis.release.set()
    assert jobs.wait(first, WAIT_SECONDS)
    assert jobs.wait(second, WAIT_SECONDS)
    assert blocking_analysis.calls == 1


# ---------- 신청 기간 ----------


def test_get_returns_backend_period_and_priority_example_unchanged(make_client):
    # Backend 테스트(storesOptionalPriority…)의 응답 예시와 키·타입까지 같아야 한다.
    expected = load_fixture("document_analysis_result_period_priority.json")
    requirements = [Requirement.model_validate(item) for item in expected["requirements"]]
    period = ApplicationPeriod(start=date(2026, 12, 1), end=date(2026, 12, 10), text="12월 모집")
    client = make_client(
        analyze=lambda request: AnalysisOutput(
            requirements_complete=True, requirements=requirements, application_period=period
        )
    )
    analysis_id = post_analysis(client, request_body(scholarshipVersion=1))
    wait_done(client, analysis_id)

    expected["analysisId"] = analysis_id
    result = get_analysis(client, analysis_id)
    assert_same_json(result, expected)
    assert set(result) == RESULT_KEYS


def test_get_returns_period_text_with_null_dates_when_no_date_was_read(make_client):
    period = ApplicationPeriod(text="예산 소진 시까지 수시 접수")
    client = make_client(
        analyze=lambda request: AnalysisOutput(
            requirements_complete=False, requirements=[], application_period=period
        )
    )
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    assert_same_json(
        get_analysis(client, analysis_id),
        {
            **empty_completed(analysis_id),
            "applicationPeriodText": "예산 소진 시까지 수시 접수",
        },
    )


def test_get_after_100_seconds_has_no_period_even_if_the_late_result_had_one(make_client, clock):
    period = ApplicationPeriod(start=date(2026, 12, 1), end=date(2026, 12, 10), text="12월 모집")
    analysis = BlockingAnalysis(
        output=AnalysisOutput(
            requirements_complete=True, requirements=[], application_period=period
        )
    )
    client = make_client(analyze=analysis, clock=clock)
    try:
        analysis_id = post_analysis(client)
        assert analysis.started.wait(WAIT_SECONDS)

        clock.advance(ANALYSIS_DEADLINE_SECONDS)
        analysis.release.set()
        wait_done(client, analysis_id)

        assert_same_json(get_analysis(client, analysis_id), empty_completed(analysis_id))
    finally:
        analysis.release.set()


def test_period_that_breaks_the_contract_is_sent_as_null_and_get_is_still_200(make_client):
    # 시작이 마감보다 늦다. Backend도 둘 다 버리는 값이라 날짜는 보내지 않고 원문만 보낸다.
    period = ApplicationPeriod(start=date(2026, 12, 10), end=date(2026, 12, 1), text="12월 모집")
    client = make_client(
        analyze=lambda request: AnalysisOutput(
            requirements_complete=True, requirements=[], application_period=period
        )
    )
    analysis_id = post_analysis(client)
    wait_done(client, analysis_id)

    result = get_analysis(client, analysis_id)
    assert result["processingStatus"] == "COMPLETED"
    assert result["requirementsComplete"] is True
    assert (result["applicationStartAt"], result["applicationEndAt"]) == (None, None)
    assert result["applicationPeriodText"] == "12월 모집"
