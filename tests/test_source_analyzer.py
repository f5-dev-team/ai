"""SourceAnalyzer: 출처를 읽은 결과에 따라 COMPLETED/FAILED가 Backend 계약대로 나가는지 확인한다."""

from contextlib import ExitStack
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.service.main import create_app
from src.service.modules.document_analysis.analyzer import (
    AnalysisOutput,
    NoUsableSourceError,
    SourceAnalyzer,
)
from src.service.modules.document_analysis.schemas import (
    AnalysisDocument,
    DocumentAnalysisRequest,
    Requirement,
)
from src.service.modules.document_analysis.sources import AnalysisInput, SourceKind, SourceLoader
from tests.contract_json import assert_same_json, load_fixture
from tests.fakes import WAIT_SECONDS
from tests.source_fakes import FakeStore, make_pdf

URL = "/api/ai/document-analyses"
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
