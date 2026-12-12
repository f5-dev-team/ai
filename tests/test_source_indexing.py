"""document-analyses가 읽은 출처를 색인에 넣는 경로.

색인 적재가 느리거나 실패해도 조건 추출의 결과와 응답이 그대로인지 확인한다.
임베딩과 LLM은 가짜를 쓴다(네트워크 없음).
"""

import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.common import config
from src.service import main
from src.service.main import create_app
from src.service.modules.condition_analysis import embedding, setup
from src.service.modules.condition_analysis.chunker import Chunk
from src.service.modules.condition_analysis.embedding import (
    BATCH_SIZE,
    EmbeddingError,
    OpenAiEmbedder,
)
from src.service.modules.condition_analysis.index import ChromaIndex
from src.service.modules.condition_analysis.ingest import SourceIndexer
from src.service.modules.document_analysis.analyzer import (
    AnalysisOutput,
    NoUsableSourceError,
    SourceAnalyzer,
)
from src.service.modules.document_analysis.schemas import (
    AnalysisDocument,
    DocumentAnalysisRequest,
)
from src.service.modules.document_analysis.sources import SourceLoader
from tests.condition_fakes import FakeEmbedder
from tests.fakes import WAIT_SECONDS, FakeClock
from tests.llm_fakes import FakeLlmClient
from tests.source_fakes import FakeStore, body_source, make_input, pdf_source

DOCUMENT_URL = "/api/ai/document-analyses"
CONDITION_URL = "/api/ai/condition-analyses"
INGEST_LOGGER = "src.service.modules.condition_analysis.ingest"
ANALYZER_LOGGER = "src.service.modules.document_analysis.analyzer"
SETUP_LOGGER = "src.service.modules.condition_analysis.setup"
BODY = "□ 지원자격 가. 3학년 이상 재학생 나. 직전 학기 평점 3.5 이상 □ 선발제외대상 - 휴학생"
SECRET_TEXT = "로그에나오면안되는공고본문"


class RecordingStore:
    """색인 대신 받는 가짜 저장소. block을 주면 테스트가 풀어줄 때까지 멈춘다."""

    def __init__(self, error: Exception | None = None, block: bool = False) -> None:
        self.error = error
        self.calls: list[tuple[str, int, list[Chunk]]] = []
        self.started = threading.Event()
        self.release = threading.Event()
        if not block:
            self.release.set()

    def replace(self, scholarship_id: str, scholarship_version: int, chunks) -> int:
        self.started.set()
        assert self.release.wait(WAIT_SECONDS)
        if self.error is not None:
            raise self.error
        self.calls.append((scholarship_id, scholarship_version, list(chunks)))
        return len(chunks)


def request_with_body(text: str = BODY) -> DocumentAnalysisRequest:
    return DocumentAnalysisRequest(
        scholarship_id="1001", scholarship_version=2, source_text=text, documents=[]
    )


def body_analyzer(**kwargs) -> SourceAnalyzer:
    return SourceAnalyzer(SourceLoader(lambda: FakeStore()), **kwargs)


def wait_until(condition, seconds: float = WAIT_SECONDS) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


# ---------- SourceIndexer.index ----------


def test_sources_are_split_and_stored_under_the_notice_and_version():
    store = RecordingStore()
    analysis_input = make_input(body_source(BODY), pdf_source("3001", ["1쪽 안내", "2쪽 안내"]))

    stored = SourceIndexer(store).index(analysis_input)

    [(scholarship_id, version, chunks)] = store.calls
    assert (scholarship_id, version) == ("1001", 2)
    assert stored == len(chunks) == 3
    assert [(chunk.document_id, chunk.page) for chunk in chunks] == [
        (None, None),
        ("3001", 1),
        ("3001", 2),
    ]


def test_indexing_logs_counts_only(caplog):
    caplog.set_level(logging.INFO, logger=INGEST_LOGGER)

    SourceIndexer(RecordingStore()).index(make_input(body_source(SECRET_TEXT)))

    [record] = caplog.records
    assert "색인 적재 완료 scholarshipId=1001 version=2 sources=1 chunks=1" in record.getMessage()
    assert SECRET_TEXT not in caplog.text


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        (EmbeddingError("APITimeoutError"), "APITimeoutError"),
        (RuntimeError(f"저장 실패: {SECRET_TEXT}"), "RuntimeError"),
    ],
)
def test_failed_indexing_returns_zero_and_logs_only_the_error_type(caplog, error, error_type):
    caplog.set_level(logging.INFO, logger=INGEST_LOGGER)

    stored = SourceIndexer(RecordingStore(error=error)).index(make_input(body_source(SECRET_TEXT)))

    assert stored == 0
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert f"errorType={error_type}" in record.getMessage()
    assert SECRET_TEXT not in caplog.text


# ---------- SourceIndexer.submit ----------


def test_submit_returns_before_the_indexing_is_done():
    store = RecordingStore(block=True)
    indexer = SourceIndexer(store)
    try:
        future = indexer.submit(make_input(body_source(BODY)))

        # 저장소가 멈춰 있는데도 submit은 돌아왔다.
        assert store.started.wait(WAIT_SECONDS)
        assert not future.done()
        store.release.set()
        assert future.result(WAIT_SECONDS) == 1
    finally:
        store.release.set()
        indexer.shutdown()


def test_submitted_notices_are_indexed_one_at_a_time_in_order():
    store = RecordingStore()
    indexer = SourceIndexer(store)
    try:
        futures = [
            indexer.submit(make_input(body_source(f"{number}번 공고 안내"))) for number in range(5)
        ]
        for future in futures:
            future.result(WAIT_SECONDS)
    finally:
        indexer.shutdown()

    assert [chunks[0].text for _, _, chunks in store.calls] == [
        f"{number}번 공고 안내" for number in range(5)
    ]


def test_submit_after_shutdown_is_refused_without_an_error(caplog):
    indexer = SourceIndexer(RecordingStore())
    indexer.shutdown()

    assert indexer.submit(make_input(body_source(BODY))) is None
    assert "색인 적재를 맡기지 못함" in caplog.text


# ---------- SourceAnalyzer가 출처를 넘기는 자리 ----------


def test_analyzer_hands_over_the_sources_it_read_before_extracting():
    order: list[str] = []
    handed = []

    def on_sources(analysis_input):
        order.append("index")
        handed.append(analysis_input)

    def extract(analysis_input):
        order.append("extract")
        return AnalysisOutput(requirements_complete=True, requirements=[])

    output = body_analyzer(extract=extract, on_sources=on_sources)(request_with_body())

    assert order == ["index", "extract"]
    assert handed[0].scholarship_id == "1001"
    assert handed[0].sources[0].pages[0].text == BODY
    assert output == AnalysisOutput(requirements_complete=True, requirements=[])


def test_analyzer_result_is_the_same_with_and_without_indexing():
    def extract(analysis_input):
        return AnalysisOutput(requirements_complete=True, requirements=[])

    without = body_analyzer(extract=extract)(request_with_body())
    with_indexing = body_analyzer(extract=extract, on_sources=lambda _: None)(request_with_body())

    assert with_indexing == without


def test_error_while_handing_over_does_not_stop_the_extraction(caplog):
    caplog.set_level(logging.INFO, logger=ANALYZER_LOGGER)

    def broken(analysis_input):
        raise RuntimeError(f"넘기기 실패: {SECRET_TEXT}")

    output = body_analyzer(on_sources=broken)(request_with_body(SECRET_TEXT))

    assert output == AnalysisOutput(requirements_complete=False, requirements=[])
    assert "출처를 색인 적재에 넘기지 못함" in caplog.text
    assert "errorType=RuntimeError" in caplog.text
    assert SECRET_TEXT not in caplog.text


def test_nothing_is_handed_over_when_no_source_could_be_read():
    handed = []
    # 저장소에 없는 첨부만 있는 요청: 읽은 출처가 하나도 없다.
    request = DocumentAnalysisRequest(
        scholarship_id="1001",
        scholarship_version=2,
        source_text=None,
        documents=[AnalysisDocument(document_id="9", object_key="k/missing.pdf")],
    )

    with pytest.raises(NoUsableSourceError):
        body_analyzer(on_sources=handed.append)(request)

    assert handed == []


# ---------- document-analyses 응답은 색인 적재를 기다리지 않는다 ----------


def run_document_analysis(client: TestClient) -> dict:
    body = {
        "scholarshipId": "1001",
        "scholarshipVersion": 2,
        "sourceText": BODY,
        "documents": [],
    }
    response = client.post(DOCUMENT_URL, json=body)
    assert response.status_code == 202, response.text
    analysis_id = response.json()["analysisId"]
    assert client.app.state.analysis_jobs.wait(analysis_id, WAIT_SECONDS)
    return client.get(f"{DOCUMENT_URL}/{analysis_id}").json()


def result_without_ids(result: dict) -> dict:
    return {key: value for key, value in result.items() if key != "analysisId"}


def test_document_analysis_finishes_while_the_indexing_is_still_stuck():
    store = RecordingStore(block=True)
    indexer = SourceIndexer(store)
    try:
        with TestClient(create_app(analyze=body_analyzer())) as client:
            expected = run_document_analysis(client)
        with TestClient(create_app(analyze=body_analyzer(on_sources=indexer.submit))) as client:
            result = run_document_analysis(client)
            # 응답이 끝난 시점에 색인 적재는 아직 저장소 안에서 멈춰 있다.
            assert store.started.wait(WAIT_SECONDS)
            assert store.calls == []

        assert result["processingStatus"] == "COMPLETED"
        assert result_without_ids(result) == result_without_ids(expected)
    finally:
        store.release.set()
        indexer.shutdown()


def test_document_analysis_is_unchanged_when_the_embedding_fails(tmp_path: Path):
    index = ChromaIndex(tmp_path / "chroma", FakeEmbedder(fail=True))
    indexer = SourceIndexer(index)
    try:
        with TestClient(create_app(analyze=body_analyzer())) as client:
            expected = run_document_analysis(client)
        with TestClient(create_app(analyze=body_analyzer(on_sources=indexer.index))) as client:
            result = run_document_analysis(client)
    finally:
        indexer.shutdown()

    assert result_without_ids(result) == result_without_ids(expected)
    assert index.has("1001", 2) is False


# ---------- 서버 조립 ----------


@pytest.fixture
def server_settings(monkeypatch, tmp_path: Path):
    """서버 환경변수를 테스트 값으로 바꾼다. 임베딩은 가짜로 바꿔 끼운다."""
    embedders: list[FakeEmbedder] = []

    def fake_embedder(model: str) -> FakeEmbedder:
        embedders.append(FakeEmbedder(model=model))
        return embedders[-1]

    monkeypatch.setattr(config, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "fake-embedding")
    monkeypatch.setattr(setup, "OpenAiEmbedder", fake_embedder)
    # 서버 조립은 조건 의견용 LLM도 만든다. 가짜로 바꿔 실제 SDK를 만들지 않게 한다.
    monkeypatch.setattr(main, "build_llm_client", lambda provider, model, effort: FakeLlmClient())
    return embedders


@pytest.mark.parametrize("directory", [None, "", "   "])
def test_no_index_when_the_folder_is_not_set(server_settings, monkeypatch, directory):
    monkeypatch.setattr(config, "CHROMA_DIR", directory)

    assert setup.build_default_index() is None


@pytest.mark.parametrize("provider", ["mock", "MOCK", "something-else"])
def test_no_index_when_the_provider_is_not_openai(server_settings, monkeypatch, provider):
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)

    assert setup.build_default_index() is None
    assert not Path(config.CHROMA_DIR).exists()


def test_index_is_opened_at_startup_without_calling_the_embedder(server_settings, caplog):
    caplog.set_level(logging.INFO, logger=SETUP_LOGGER)

    index = setup.build_default_index()

    assert isinstance(index, ChromaIndex)
    assert Path(config.CHROMA_DIR).is_dir()
    [embedder] = server_settings
    assert embedder.model == "fake-embedding"
    assert embedder.calls == []
    assert "공고 원문 색인 준비 chunks=0 embeddingModel=fake-embedding" in caplog.text


def test_server_runs_without_an_index_when_the_folder_cannot_be_opened(
    server_settings, monkeypatch, tmp_path: Path, caplog
):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(config, "CHROMA_DIR", str(blocker))

    assert setup.build_default_index() is None
    assert "공고 원문 색인을 열지 못했습니다" in caplog.text


def test_default_app_without_an_index_answers_404(monkeypatch):
    monkeypatch.setattr(main, "build_default_index", lambda: None)
    monkeypatch.setattr(main, "build_default_analyzer", lambda on_sources=None: body_analyzer())

    with TestClient(main.build_default_app()) as client:
        response = client.post(CONDITION_URL, json=condition_request())

    assert response.status_code == 404


def condition_request(version: int = 2) -> dict:
    return {
        "scholarshipId": "1001",
        "scholarshipVersion": version,
        "studentProfile": {},
        "conditions": [
            {
                "conditionId": "1",
                "field": "other",
                "description": "휴학생이 아닌 사람",
                "sourceQuote": "휴학생",
            }
        ],
    }


def test_default_app_indexes_what_document_analysis_read(server_settings, monkeypatch):
    index = setup.build_default_index()
    monkeypatch.setattr(main, "build_default_index", lambda: index)
    # 서버용 분석기는 S3와 LLM을 쓴다. 출처를 넘기는 연결만 보려고 본문만 읽는 분석기로 바꾼다.
    monkeypatch.setattr(
        main,
        "build_default_analyzer",
        lambda on_sources=None: body_analyzer(on_sources=on_sources),
    )

    with TestClient(main.build_default_app()) as client:
        before = client.post(CONDITION_URL, json=condition_request())
        result = run_document_analysis(client)
        assert wait_until(lambda: index.has("1001", 2))
        after = client.post(CONDITION_URL, json=condition_request())
        other_version = client.post(CONDITION_URL, json=condition_request(version=3))

    assert result["processingStatus"] == "COMPLETED"
    assert before.status_code == 404
    # 색인이 생긴 뒤에는 404가 아니다(판정은 다음 단계에서 붙인다).
    assert after.status_code != 404
    assert other_version.status_code == 404
    # 짧은 본문이라 chunk 하나에 그대로 들어간다.
    assert [chunk.text for chunk in index.chunks("1001", 2)] == [BODY]


def test_indexing_thread_is_stopped_when_the_server_shuts_down(server_settings, monkeypatch):
    stopped = []
    monkeypatch.setattr(main, "build_default_index", setup.build_default_index)
    monkeypatch.setattr(main, "build_default_analyzer", lambda on_sources=None: body_analyzer())
    real_shutdown = SourceIndexer.shutdown

    def recording_shutdown(self):
        stopped.append(True)
        real_shutdown(self)

    monkeypatch.setattr(SourceIndexer, "shutdown", recording_shutdown)

    with TestClient(main.build_default_app()):
        assert stopped == []

    assert stopped == [True]


# ---------- OpenAiEmbedder ----------


class FakeEmbeddingSdk:
    """openai SDK의 embeddings.create만 흉내 낸다. 응답 순서를 일부러 뒤집어 돌려준다."""

    def __init__(self, error: Exception | None = None, drop_last: bool = False) -> None:
        self.error = error
        self.drop_last = drop_last
        self.calls: list[dict] = []
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        data = [
            SimpleNamespace(index=position, embedding=[float(len(text)), float(position)])
            for position, text in enumerate(kwargs["input"])
        ]
        if self.drop_last:
            data = data[:-1]
        return SimpleNamespace(data=list(reversed(data)))


def test_embedder_sends_the_model_and_timeout_and_keeps_the_order():
    sdk = FakeEmbeddingSdk()
    embedder = OpenAiEmbedder("text-embedding-3-small", sdk_factory=lambda: sdk, timeout=7.0)

    vectors = embedder.embed(["가", "나다", "라마바"])

    assert vectors == [[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]]
    [call] = sdk.calls
    assert call == {
        "model": "text-embedding-3-small",
        "input": ["가", "나다", "라마바"],
        "timeout": 7.0,
    }


class TickingSdk(FakeEmbeddingSdk):
    """호출 한 번에 정해 둔 시간이 걸리는 것처럼 시계를 넘긴다."""

    def __init__(self, clock: FakeClock, seconds: float) -> None:
        super().__init__()
        self._clock = clock
        self._seconds = seconds

    def _create(self, **kwargs):
        self._clock.advance(self._seconds)
        return super()._create(**kwargs)


def many_texts(batches: int) -> list[str]:
    return [f"글 {number}" for number in range(embedding.BATCH_SIZE * batches)]


def test_time_given_to_embed_covers_all_batches_together():
    # 조건이 많은 요청은 질의를 여러 번에 나눠 보낸다. 번마다 같은 제한 시간을 주면
    # 합쳐서 요청의 시간 예산을 넘긴다. 앞 호출이 쓴 시간을 빼고 남은 시간만 준다.
    clock = FakeClock()
    sdk = TickingSdk(clock, seconds=1.0)
    embedder = OpenAiEmbedder("m", sdk_factory=lambda: sdk, clock=clock)

    vectors = embedder.embed(many_texts(3), timeout=2.5)

    assert len(vectors) == embedding.BATCH_SIZE * 3
    assert [call["timeout"] for call in sdk.calls] == [2.5, 1.5, 0.5]


def test_embed_stops_before_a_batch_when_its_time_is_used_up():
    clock = FakeClock()
    sdk = TickingSdk(clock, seconds=1.0)
    embedder = OpenAiEmbedder("m", sdk_factory=lambda: sdk, clock=clock)

    with pytest.raises(EmbeddingError) as caught:
        embedder.embed(many_texts(5), timeout=2.5)

    # 세 번째 호출까지 2.5초를 다 썼다. 네 번째는 부르지 않는다.
    assert caught.value.error_type == "TimeoutError"
    assert len(sdk.calls) == 3


def test_indexing_keeps_the_same_time_limit_for_every_batch():
    # 색인 적재(시간을 따로 주지 않음)는 호출마다 기본 제한 시간을 그대로 쓴다.
    clock = FakeClock()
    sdk = TickingSdk(clock, seconds=4.0)
    embedder = OpenAiEmbedder("m", sdk_factory=lambda: sdk, timeout=7.0, clock=clock)

    embedder.embed(many_texts(3))

    assert [call["timeout"] for call in sdk.calls] == [7.0, 7.0, 7.0]


def test_embedder_sends_many_texts_in_batches():
    sdk = FakeEmbeddingSdk()
    texts = [f"글 {number}" for number in range(BATCH_SIZE * 2 + 5)]

    vectors = OpenAiEmbedder("m", sdk_factory=lambda: sdk).embed(texts)

    assert [len(call["input"]) for call in sdk.calls] == [BATCH_SIZE, BATCH_SIZE, 5]
    assert len(vectors) == len(texts)


def test_embedder_makes_the_sdk_once_and_only_when_used():
    made = []

    def factory():
        made.append(True)
        return FakeEmbeddingSdk()

    embedder = OpenAiEmbedder("m", sdk_factory=factory)
    assert made == []

    embedder.embed(["가"])
    embedder.embed(["나"])

    assert made == [True]


def test_embedder_reports_only_the_error_type():
    sdk = FakeEmbeddingSdk(error=TimeoutError(f"요청 본문: {SECRET_TEXT}"))

    with pytest.raises(EmbeddingError) as caught:
        OpenAiEmbedder("m", sdk_factory=lambda: sdk).embed([SECRET_TEXT])

    assert caught.value.error_type == "TimeoutError"
    assert SECRET_TEXT not in str(caught.value)
    assert caught.value.__cause__ is None


def test_embedder_fails_when_the_sdk_cannot_be_made():
    def factory():
        raise RuntimeError("키 없음")

    with pytest.raises(EmbeddingError) as caught:
        OpenAiEmbedder("m", sdk_factory=factory).embed(["가"])

    assert caught.value.error_type == "RuntimeError"


def test_embedder_fails_when_a_vector_is_missing():
    sdk = FakeEmbeddingSdk(drop_last=True)

    with pytest.raises(EmbeddingError) as caught:
        OpenAiEmbedder("m", sdk_factory=lambda: sdk).embed(["가", "나"])

    assert caught.value.error_type == "VectorCountMismatch"
