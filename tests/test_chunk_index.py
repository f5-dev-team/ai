"""Chroma 색인: 넣기, 버전 교체, 찾기, 사용 통계 끄기.

실제 Chroma를 임시 폴더에 열어 확인한다. 임베딩은 가짜를 쓴다(네트워크 없음).
"""

from pathlib import Path

import pytest

from src.common import config
from src.service.modules.condition_analysis import index as index_module
from src.service.modules.condition_analysis import setup
from src.service.modules.condition_analysis.chunker import Chunk
from src.service.modules.condition_analysis.embedding import EmbeddingError
from src.service.modules.condition_analysis.index import ChromaIndex, client_settings
from src.service.modules.condition_analysis.service import ConditionAnalyzer
from tests.condition_fakes import FakeEmbedder

CHUNKS = [
    Chunk(None, None, 0, "2026학년도 2학기 장학생 선발 안내"),
    Chunk(
        None, None, 1, "□ 지원자격 가. 3학년 이상 재학생 나. 직전 학기 평점 3.5 이상", "□ 지원자격"
    ),
    Chunk("3001", 2, 2, "□ 선발제외대상\n- 휴학생\n- 타 장학금 수혜자", "□ 선발제외대상"),
]


@pytest.fixture(autouse=True)
def no_default_embedding(monkeypatch):
    """Chroma의 기본 임베딩(모델을 내려받아 계산)이 불리면 테스트를 실패시킨다."""
    from chromadb.api import types

    def forbidden(self, input):
        raise AssertionError("Chroma 기본 임베딩 함수가 불렸다")

    monkeypatch.setattr(types.DefaultEmbeddingFunction, "__call__", forbidden)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def index(tmp_path: Path, embedder: FakeEmbedder) -> ChromaIndex:
    return ChromaIndex(tmp_path / "chroma", embedder)


# ---------- 사용 통계 ----------


def test_client_settings_turn_off_usage_statistics_and_tracing():
    settings = client_settings()

    assert settings.anonymized_telemetry is False
    assert settings.chroma_otel_granularity == "none"
    assert settings.chroma_otel_collection_endpoint == ""


def test_environment_variables_cannot_turn_statistics_back_on(monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "true")
    monkeypatch.setenv("CHROMA_OTEL_GRANULARITY", "all")
    monkeypatch.setenv("CHROMA_OTEL_COLLECTION_ENDPOINT", "http://collector.invalid:4317")

    settings = client_settings()

    assert settings.anonymized_telemetry is False
    assert settings.chroma_otel_granularity == "none"
    assert settings.chroma_otel_collection_endpoint == ""


def test_the_client_the_index_opens_has_statistics_off(tmp_path: Path, embedder: FakeEmbedder):
    opened = []

    def recording_factory(path: Path):
        client = index_module._create_client(path)
        opened.append(client)
        return client

    index = ChromaIndex(tmp_path / "chroma", embedder, client_factory=recording_factory)
    index.replace("1001", 2, CHUNKS)

    [client] = opened
    settings = client.get_settings()
    assert settings.anonymized_telemetry is False
    assert settings.chroma_otel_granularity == "none"
    assert settings.chroma_otel_collection_endpoint == ""
    assert settings.is_persistent is True


def test_no_tracing_exporter_is_installed(index: ChromaIndex):
    from chromadb.telemetry import opentelemetry as chroma_otel

    index.replace("1001", 2, CHUNKS)

    # 추적 단계가 none이면 Chroma는 추적기를 만들지 않는다.
    assert chroma_otel.tracer is None
    assert chroma_otel.granularity == chroma_otel.OpenTelemetryGranularity.NONE


# ---------- 넣기와 꺼내기 ----------


def test_empty_index_has_nothing(index: ChromaIndex):
    assert index.has("1001", 2) is False
    assert index.chunks("1001", 2) == []
    assert index.count() == 0


def test_stored_chunks_come_back_unchanged(index: ChromaIndex):
    assert index.replace("1001", 2, CHUNKS) == 3

    assert index.has("1001", 2) is True
    # 본문의 documentId·page는 None으로, 줄바꿈과 제목도 그대로 돌아온다.
    assert index.chunks("1001", 2) == CHUNKS


def test_gap_between_chunks_is_stored_and_read_back(index: ChromaIndex):
    chunks = [
        Chunk(None, None, 0, "신청자격은재학생으로서직전학기", "", ""),
        Chunk(None, None, 1, "평점삼점오이상인자로한다.", "", ""),
        Chunk(None, None, 2, "다음 문장은 띄어 쓴다.", "", " "),
        Chunk(None, None, 3, "- 줄을 바꾼 항목", "", "\n"),
    ]

    index.replace("1001", 2, chunks)

    assert index.chunks("1001", 2) == chunks
    assert [chunk.gap for chunk in index.search("1001", 2, ["평점"], 4)[0]].count(None) == 0


def test_chunk_stored_without_a_gap_comes_back_without_one(index: ChromaIndex):
    # 사이 글을 저장하기 전에 만든 색인과 같은 모양이다.
    index.replace("1001", 2, CHUNKS)

    assert [chunk.gap for chunk in index.chunks("1001", 2)] == [None, None, None]


def test_has_is_exact_about_id_and_version(index: ChromaIndex):
    index.replace("1001", 2, CHUNKS)

    assert index.has("1001", 1) is False
    assert index.has("1001", 3) is False
    assert index.has("100", 2) is False
    assert index.has("10012", 2) is False


def test_index_is_kept_on_disk(tmp_path: Path, embedder: FakeEmbedder):
    ChromaIndex(tmp_path / "chroma", embedder).replace("1001", 2, CHUNKS)

    reopened = ChromaIndex(tmp_path / "chroma", FakeEmbedder())

    assert reopened.chunks("1001", 2) == CHUNKS


def test_folder_is_created_when_missing(tmp_path: Path, embedder: FakeEmbedder):
    target = tmp_path / "a" / "b" / "chroma"

    ChromaIndex(target, embedder).replace("1001", 2, CHUNKS)

    assert target.is_dir()


def test_no_chunks_stores_nothing_and_keeps_the_old_version(index: ChromaIndex, embedder):
    index.replace("1001", 2, CHUNKS)

    assert index.replace("1001", 3, []) == 0

    assert index.has("1001", 3) is False
    assert index.has("1001", 2) is True
    assert len(embedder.calls) == 1


# ---------- 버전 교체 ----------


def test_new_version_replaces_older_versions_of_the_same_notice(index: ChromaIndex):
    index.replace("1001", 1, CHUNKS[:1])
    index.replace("1001", 2, CHUNKS)
    index.replace("2002", 1, CHUNKS[:2])

    index.replace("1001", 3, CHUNKS[:2])

    assert index.has("1001", 1) is False
    assert index.has("1001", 2) is False
    assert index.chunks("1001", 3) == CHUNKS[:2]
    # 다른 공고는 그대로다.
    assert index.chunks("2002", 1) == CHUNKS[:2]
    assert index.count() == 4


def test_an_older_version_arriving_late_does_not_remove_the_newer_one(index: ChromaIndex):
    index.replace("1001", 3, CHUNKS)

    index.replace("1001", 2, CHUNKS[:1])

    assert index.chunks("1001", 3) == CHUNKS
    assert index.chunks("1001", 2) == CHUNKS[:1]


def test_same_version_again_overwrites_and_drops_leftover_chunks(index: ChromaIndex):
    index.replace("1001", 2, CHUNKS)

    index.replace("1001", 2, CHUNKS[:1])

    assert index.chunks("1001", 2) == CHUNKS[:1]
    assert index.count() == 1


def test_failed_embedding_leaves_the_index_as_it_was(tmp_path: Path):
    path = tmp_path / "chroma"
    ChromaIndex(path, FakeEmbedder()).replace("1001", 2, CHUNKS)
    failing = ChromaIndex(path, FakeEmbedder(fail=True))

    with pytest.raises(EmbeddingError):
        failing.replace("1001", 3, CHUNKS[:1])

    assert failing.has("1001", 3) is False
    assert failing.chunks("1001", 2) == CHUNKS


# ---------- 검색 ----------


def test_search_returns_the_closest_chunks_first(index: ChromaIndex):
    index.replace("1001", 2, CHUNKS)

    [found] = index.search("1001", 2, ["휴학생과 타 장학금 수혜자는 제외"], limit=2)

    assert len(found) == 2
    assert found[0] == CHUNKS[2]


def test_search_answers_each_query_in_order(index: ChromaIndex):
    index.replace("1001", 2, CHUNKS)

    found = index.search("1001", 2, ["직전 학기 평점 3.5 이상", "휴학생 제외"], limit=1)

    assert [chunks[0].order for chunks in found] == [1, 2]


def test_search_stays_inside_the_notice_and_version(index: ChromaIndex):
    index.replace("1001", 2, CHUNKS[:2])
    index.replace("2002", 1, CHUNKS[2:])

    [found] = index.search("1001", 2, ["휴학생 제외"], limit=5)

    assert {chunk.order for chunk in found} == {0, 1}
    assert index.search("1001", 9, ["휴학생 제외"], limit=5) == [[]]


def test_search_with_no_queries_does_not_call_the_embedder(index: ChromaIndex, embedder):
    assert index.search("1001", 2, [], limit=3) == []
    assert embedder.calls == []


def test_search_ignores_chunks_embedded_with_another_model(tmp_path: Path):
    path = tmp_path / "chroma"
    ChromaIndex(path, FakeEmbedder(model="old-model")).replace("1001", 2, CHUNKS)

    other = ChromaIndex(path, FakeEmbedder(model="new-model"))

    # 원문은 그대로 꺼낼 수 있지만, 다른 모델의 벡터와는 거리를 재지 않는다.
    assert other.chunks("1001", 2) == CHUNKS
    assert other.search("1001", 2, ["휴학생 제외"], limit=3) == [[]]


def test_heading_is_embedded_with_the_chunk_but_not_stored_in_its_text(index, embedder):
    continued = Chunk(None, None, 0, "다. 소득 8구간 이하인 자", "□ 지원자격")

    index.replace("1001", 2, [continued])

    assert embedder.calls == [["□ 지원자격\n다. 소득 8구간 이하인 자"]]
    assert index.chunks("1001", 2) == [continued]


def test_heading_is_not_repeated_when_the_chunk_starts_with_it(index, embedder):
    index.replace("1001", 2, CHUNKS[1:2])

    assert embedder.calls == [[CHUNKS[1].text]]


# ---------- 조건 분석기와 이어지는지 ----------


def test_analyzer_answers_404_or_200_by_what_the_index_holds(index: ChromaIndex):
    from fastapi.testclient import TestClient

    from src.service.main import create_app
    from tests.test_condition_analyses_api import URL, make_request, quote_opinion

    request = make_request()
    index.replace(request["scholarshipId"], request["scholarshipVersion"], CHUNKS)
    # 판정 함수는 다음 단계에서 붙인다. 여기서는 색인이 있는지에 따라 갈리는 것만 본다.
    app = create_app(condition_analyze=ConditionAnalyzer(index, opinion=quote_opinion))

    with TestClient(app) as client:
        indexed = client.post(URL, json=request)
        other_version = client.post(
            URL, json=make_request(scholarshipVersion=request["scholarshipVersion"] + 1)
        )

    assert indexed.status_code == 200, indexed.text
    assert other_version.status_code == 404


def test_tests_do_not_open_the_server_index_folder(tmp_path: Path):
    # 개발자의 셸에 CHROMA_DIR이 있어도 테스트는 그 값을 읽지 않는다(conftest가 먼저 지운다).
    # 앱 설정을 conftest 다음에 불러왔으므로 설정값도 비어 있다.
    assert not config.CHROMA_DIR
    # 설정값이 있더라도 테스트 환경(LLM_PROVIDER=mock)의 서버용 색인은 폴더를 만들지 않는다.
    folder = tmp_path / "server-chroma"
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(config, "CHROMA_DIR", str(folder))
        assert setup.build_default_index() is None
    assert not folder.exists()
