"""SourceAnalyzer: 출처를 읽은 결과에 따라 COMPLETED/FAILED가 Backend 계약대로 나가는지 확인한다."""

import logging
from contextlib import ExitStack
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.common import config
from src.service.main import create_app
from src.service.modules.document_analysis.analyzer import (
    AnalysisOutput,
    NoUsableSourceError,
    SourceAnalyzer,
    build_default_analyzer,
)
from src.service.modules.document_analysis.extractor import (
    ConditionExtractionError,
    ConditionExtractor,
)
from src.service.modules.document_analysis.llm import LlmErrorKind
from src.service.modules.document_analysis.period import ApplicationPeriod
from src.service.modules.document_analysis.schemas import (
    AnalysisDocument,
    DocumentAnalysisRequest,
    Requirement,
)
from src.service.modules.document_analysis.sources import AnalysisInput, SourceKind, SourceLoader
from tests.contract_json import NO_PERIOD, assert_same_json, load_fixture
from tests.fakes import WAIT_SECONDS
from tests.llm_fakes import FakeLlmClient, answer, cond, llm_error
from tests.source_fakes import FakeStore, make_pdf

URL = "/api/ai/document-analyses"
ANALYZER_LOGGER = "src.service.modules.document_analysis.analyzer"
BODY = "지원 자격: 직전 학기 평점 4.5 만점 기준 3.5 이상"
# 요청 fixture의 첨부 objectKey(가짜 값)
FIXTURE_KEY = load_fixture("document_analysis_request.json")["documents"][0]["objectKey"]


def make_request(
    source_text: str | None, documents: list[tuple[str, str]]
) -> DocumentAnalysisRequest:
    return DocumentAnalysisRequest(
        scholarship_id="1001",
        scholarship_version=2,
        source_text=source_text,
        documents=[AnalysisDocument(document_id=d, object_key=k) for d, k in documents],
    )


def analyzer_with(store: FakeStore, tmp_path: Path, extract=None) -> SourceAnalyzer:
    loader = SourceLoader(lambda: store, temp_root=tmp_path)
    return SourceAnalyzer(loader) if extract is None else SourceAnalyzer(loader, extract)


@pytest.fixture
def make_client():
    with ExitStack() as stack:

        def _make(analyze) -> TestClient:
            return stack.enter_context(
                TestClient(create_app(analyze=analyze), follow_redirects=False)
            )

        yield _make


def run_request(client: TestClient, body: dict) -> dict:
    response = client.post(URL, json=body)
    assert response.status_code == 202, response.text
    assert_same_json(
        response.json(),
        {"analysisId": response.json()["analysisId"], "processingStatus": "QUEUED"},
    )
    analysis_id = response.json()["analysisId"]
    assert client.app.state.analysis_jobs.wait(analysis_id, WAIT_SECONDS)
    result = client.get(f"{URL}/{analysis_id}")
    assert result.status_code == 200, result.text
    return result.json()


def test_body_only_returns_incomplete_empty_output(tmp_path):
    output = analyzer_with(FakeStore(), tmp_path)(make_request(BODY, []))

    assert output == AnalysisOutput(requirements_complete=False, requirements=[])


def test_no_body_and_every_attachment_failed_raises(tmp_path):
    analyzer = analyzer_with(FakeStore(), tmp_path)  # 모든 키가 404

    with pytest.raises(NoUsableSourceError):
        analyzer(make_request(None, [("3001", "k/a.pdf"), ("3002", "k/b.docx")]))


def test_api_returns_failed_when_nothing_could_be_read(make_client, tmp_path):
    client = make_client(analyzer_with(FakeStore(), tmp_path))
    body = load_fixture("document_analysis_request.json")
    body["sourceText"] = None

    result = run_request(client, body)

    assert_same_json(
        result,
        {
            "analysisId": result["analysisId"],
            "scholarshipId": "1001",
            "scholarshipVersion": 2,
            "processingStatus": "FAILED",
            "requirementsComplete": None,
            "requirements": None,
            **NO_PERIOD,
        },
    )


def test_api_returns_completed_empty_when_body_ok_and_attachment_failed(make_client, tmp_path):
    client = make_client(analyzer_with(FakeStore(), tmp_path))
    body = load_fixture("document_analysis_request.json")  # 첨부는 가짜 S3에 없어 404
    body["sourceText"] = BODY

    result = run_request(client, body)

    assert_same_json(
        result,
        {
            "analysisId": result["analysisId"],
            "scholarshipId": "1001",
            "scholarshipVersion": 2,
            "processingStatus": "COMPLETED",
            "requirementsComplete": False,
            "requirements": [],
            **NO_PERIOD,
        },
    )


def test_api_returns_completed_empty_when_attachment_was_read(make_client, tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", ["Eligibility GPA 3.5"])
    client = make_client(analyzer_with(FakeStore({FIXTURE_KEY: pdf}), tmp_path))
    body = load_fixture("document_analysis_request.json")
    body["sourceText"] = None

    result = run_request(client, body)

    assert result["processingStatus"] == "COMPLETED"
    assert result["requirementsComplete"] is False
    assert result["requirements"] == []


def test_store_creation_error_still_completes_when_body_exists(tmp_path):
    def broken_factory():
        raise RuntimeError("client 생성 실패")

    analyzer = SourceAnalyzer(SourceLoader(broken_factory, temp_root=tmp_path))

    output = analyzer(make_request(BODY, [("3001", "k/a.pdf")]))

    assert output == AnalysisOutput(requirements_complete=False, requirements=[])


def test_skipped_document_forces_requirements_complete_false(tmp_path):
    def extract_claims_complete(analysis_input: AnalysisInput) -> AnalysisOutput:
        return AnalysisOutput(requirements_complete=True, requirements=[])

    analyzer = analyzer_with(FakeStore(), tmp_path, extract_claims_complete)

    with_skip = analyzer(make_request(BODY, [("3001", "k/a.pdf")]))
    without_skip = analyzer(make_request(BODY, []))

    assert with_skip.requirements_complete is False
    assert without_skip.requirements_complete is True


def test_api_returns_extracted_conditions_in_contract_form(make_client, tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", ["Notice", "Eligibility: GPA 3.5 or higher"])
    llm = FakeLlmClient(
        by_marker={
            "지원 자격:": [
                [
                    cond(
                        "직전 학기 평점 4.5 만점 기준 3.5 이상",
                        "previousSemesterGpa",
                        "GTE",
                        3.5,
                        scale=4.5,
                        description="직전 학기 평점 3.5 이상(4.5 만점)",
                    )
                ]
            ],
            "Eligibility": [[cond("GPA 3.5 or higher", "other", "TEXT", description="성적 기준")]],
        }
    )
    analyzer = analyzer_with(FakeStore({FIXTURE_KEY: pdf}), tmp_path, ConditionExtractor(llm))
    client = make_client(analyzer)
    body = load_fixture("document_analysis_request.json")
    body["sourceText"] = BODY

    result = run_request(client, body)

    assert_same_json(
        result,
        {
            "analysisId": result["analysisId"],
            "scholarshipId": "1001",
            "scholarshipVersion": 2,
            "processingStatus": "COMPLETED",
            "requirementsComplete": True,
            "requirements": [
                {
                    "field": "previousSemesterGpa",
                    "operator": "GTE",
                    "expectedValue": 3.5,
                    "gpaScale": 4.5,
                    "required": True,
                    "description": "직전 학기 평점 3.5 이상(4.5 만점)",
                    "sourceQuote": "직전 학기 평점 4.5 만점 기준 3.5 이상",
                    "sourceLocation": None,
                    "priority": 2,
                },
                {
                    "field": "other",
                    "operator": "TEXT",
                    "expectedValue": None,
                    "gpaScale": None,
                    "required": True,
                    "description": "성적 기준",
                    "sourceQuote": "GPA 3.5 or higher",
                    "sourceLocation": {
                        "documentId": body["documents"][0]["documentId"],
                        "page": 2,
                        "section": None,
                    },
                    "priority": 2,
                },
            ],
            # 가짜 LLM이 신청 기간 구절을 주지 않았다. 키만 나가고 값은 null이다.
            **NO_PERIOD,
        },
    )


def test_api_drops_contract_violation_and_reports_incomplete(make_client, tmp_path):
    llm = FakeLlmClient(
        [
            [
                cond("직전 학기 평점 4.5 만점 기준 3.5 이상", "previousSemesterGpa", "GTE", 3.5),
                # 인용문은 원문에 있지만 값이 계약 6-3 위반이다(숫자 field에 문자열).
                cond("지원 자격", "grade", "EQ", "3학년"),
            ]
        ]
    )
    client = make_client(analyzer_with(FakeStore(), tmp_path, ConditionExtractor(llm)))
    body = load_fixture("document_analysis_request_text_only.json")
    body["sourceText"] = BODY

    result = run_request(client, body)

    assert result["processingStatus"] == "COMPLETED"
    assert result["requirementsComplete"] is False
    assert [item["field"] for item in result["requirements"]] == ["previousSemesterGpa"]


def test_api_returns_failed_when_every_llm_call_failed(make_client, tmp_path):
    llm = FakeLlmClient([llm_error(LlmErrorKind.TIMEOUT)])
    client = make_client(analyzer_with(FakeStore(), tmp_path, ConditionExtractor(llm)))
    body = load_fixture("document_analysis_request_text_only.json")
    body["sourceText"] = BODY

    result = run_request(client, body)

    assert_same_json(
        result,
        {
            "analysisId": result["analysisId"],
            "scholarshipId": result["scholarshipId"],
            "scholarshipVersion": result["scholarshipVersion"],
            "processingStatus": "FAILED",
            "requirementsComplete": None,
            "requirements": None,
            **NO_PERIOD,
        },
    )


def test_default_analyzer_with_mock_provider_warns_and_is_never_complete(monkeypatch, caplog):
    monkeypatch.setattr(config, "LLM_PROVIDER", "mock")

    with caplog.at_level(logging.WARNING, logger=ANALYZER_LOGGER):
        analyzer = build_default_analyzer()
    output = analyzer(make_request(BODY, []))

    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1
    assert "LLM_PROVIDER=mock" in warnings[0]
    assert "requirementsComplete=false" in warnings[0]
    assert output == AnalysisOutput(requirements_complete=False, requirements=[])


@pytest.mark.parametrize("provider", [None, "", "openai"])
def test_default_analyzer_without_api_key_fails_the_analysis(monkeypatch, caplog, provider):
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # 키가 없으면 SDK가 요청 전에 멈춘다

    with caplog.at_level(logging.WARNING, logger=ANALYZER_LOGGER):
        analyzer = build_default_analyzer()

    assert caplog.records == []  # openai는 정상 설정이라 기동 때 경고가 없다
    with pytest.raises(ConditionExtractionError):
        analyzer(make_request(BODY, []))


def test_default_analyzer_with_unknown_provider_logs_error_and_fails(monkeypatch, caplog):
    monkeypatch.setattr(config, "LLM_PROVIDER", "sk-잘못-붙여-넣은-값")

    with caplog.at_level(logging.WARNING, logger=ANALYZER_LOGGER):
        analyzer = build_default_analyzer()

    (record,) = caplog.records
    assert record.levelno == logging.ERROR
    assert "sk-" not in record.getMessage()  # 값은 로그에 남기지 않는다
    with pytest.raises(ConditionExtractionError):
        analyzer(make_request(BODY, []))


def test_extract_receives_analysis_input_and_its_output_is_returned(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", ["Eligibility GPA 3.5"])
    received: list[AnalysisInput] = []
    requirement = Requirement(
        field="other", operator="TEXT", expected_value=None, required=True, description="확인"
    )

    def extract(analysis_input: AnalysisInput) -> AnalysisOutput:
        received.append(analysis_input)
        return AnalysisOutput(requirements_complete=True, requirements=[requirement])

    analyzer = analyzer_with(FakeStore({"k/a.pdf": pdf}), tmp_path, extract)
    output = analyzer(make_request(BODY, [("3001", "k/a.pdf")]))

    assert output == AnalysisOutput(requirements_complete=True, requirements=[requirement])
    assert len(received) == 1
    sources = received[0].sources
    assert [(s.document_id, s.kind) for s in sources] == [
        (None, SourceKind.BODY),
        ("3001", SourceKind.PDF),
    ]
    assert sources[1].pages[0].page == 1


# ---------- 신청 기간: 요청의 게시일·제목 → 추출 → 응답 ----------

PERIOD_QUOTE = "12. 1.(화) ~ 12. 18.(금)"
PERIOD_BODY = f"{BODY} 신청기간: {PERIOD_QUOTE} 접수방법: 방문"


def test_published_date_and_title_reach_the_extract_function(tmp_path):
    received: list[AnalysisInput] = []

    def extract(analysis_input: AnalysisInput) -> AnalysisOutput:
        received.append(analysis_input)
        return AnalysisOutput(requirements_complete=True, requirements=[])

    request = DocumentAnalysisRequest(
        scholarship_id="1001",
        scholarship_version=2,
        source_text=BODY,
        documents=[],
        published_date="2026-11-20",
        title="2026년 2학기 장학생 선발",
    )
    analyzer_with(FakeStore(), tmp_path, extract)(request)

    (analysis_input,) = received
    assert analysis_input.published_date == date(2026, 11, 20)
    assert analysis_input.title == "2026년 2학기 장학생 선발"


def test_period_is_kept_when_a_skipped_document_forces_incomplete(tmp_path):
    period = ApplicationPeriod(end=date(2026, 12, 18), text="12월 18일까지")

    def extract(analysis_input: AnalysisInput) -> AnalysisOutput:
        return AnalysisOutput(
            requirements_complete=True, requirements=[], application_period=period
        )

    analyzer = analyzer_with(FakeStore(), tmp_path, extract)  # 첨부는 가짜 S3에 없어 건너뛴다

    output = analyzer(make_request(BODY, [("3001", "k/a.pdf")]))

    assert output.requirements_complete is False
    assert output.application_period == period


def period_request_body(**changes) -> dict:
    body = load_fixture("document_analysis_request_text_only.json")
    body["sourceText"] = PERIOD_BODY
    body.update(changes)
    return body


def test_api_returns_the_period_read_from_the_quote_with_the_year_of_the_published_date(
    make_client, tmp_path
):
    llm = FakeLlmClient([answer([], PERIOD_QUOTE)])
    client = make_client(analyzer_with(FakeStore(), tmp_path, ConditionExtractor(llm)))

    result = run_request(client, period_request_body(publishedDate="2026-11-20", title="장학 공고"))

    assert_same_json(
        result,
        {
            "analysisId": result["analysisId"],
            "scholarshipId": result["scholarshipId"],
            "scholarshipVersion": result["scholarshipVersion"],
            "processingStatus": "COMPLETED",
            "requirementsComplete": True,
            "requirements": [],
            "applicationStartAt": "2026-12-01",
            "applicationEndAt": "2026-12-18",
            "applicationPeriodText": PERIOD_QUOTE,
        },
    )


def test_api_reads_the_year_from_the_weekday_when_the_published_date_is_missing(
    make_client, tmp_path
):
    # 게시일이 없다. 제목의 연도(2026)와 그 전 해 가운데 화·금요일이 맞는 해는 2026년뿐이다.
    llm = FakeLlmClient([answer([], PERIOD_QUOTE)])
    client = make_client(analyzer_with(FakeStore(), tmp_path, ConditionExtractor(llm)))

    result = run_request(
        client, period_request_body(publishedDate=None, title="2026년 2학기 장학생 선발")
    )

    assert (result["applicationStartAt"], result["applicationEndAt"]) == (
        "2026-12-01",
        "2026-12-18",
    )


def test_api_sends_only_the_text_when_the_llm_quote_is_not_a_readable_date(make_client, tmp_path):
    llm = FakeLlmClient([answer([], "접수방법: 방문")])
    client = make_client(analyzer_with(FakeStore(), tmp_path, ConditionExtractor(llm)))

    result = run_request(client, period_request_body(publishedDate="2026-11-20"))

    assert (result["applicationStartAt"], result["applicationEndAt"]) == (None, None)
    assert result["applicationPeriodText"] == "접수방법: 방문"
    assert result["requirementsComplete"] is True


def test_api_sends_no_period_when_the_llm_quote_is_not_in_the_notice(make_client, tmp_path):
    llm = FakeLlmClient([answer([], "12. 1.(화) ~ 12. 28.(월)")])
    client = make_client(analyzer_with(FakeStore(), tmp_path, ConditionExtractor(llm)))

    result = run_request(client, period_request_body(publishedDate="2026-11-20"))

    assert result["processingStatus"] == "COMPLETED"
    assert result["requirementsComplete"] is True
    for key, value in NO_PERIOD.items():
        assert result[key] is value
