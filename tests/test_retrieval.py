"""조건마다 LLM에 보여 줄 원문 조각을 고르는 규칙.

인용문이 든 chunk는 항상 들어가고, chunk 경계에 걸친 인용문은 이웃 chunk를 이어서 넣는다.
"""

import logging
from pathlib import Path

import pytest

from src.service.modules.condition_analysis import retrieval
from src.service.modules.condition_analysis.chunker import Chunk
from src.service.modules.condition_analysis.embedding import EmbeddingError
from src.service.modules.condition_analysis.index import ChromaIndex
from src.service.modules.condition_analysis.retrieval import Passage, select_passages
from src.service.modules.condition_analysis.schemas import ConditionInput
from tests.condition_fakes import FakeEmbedder

SECRET_TEXT = "로그에나오면안되는조건설명"


def chunk(order: int, text: str, document_id: str | None = None, page: int | None = None) -> Chunk:
    return Chunk(document_id, page, order, text)


def condition(
    condition_id: str = "1",
    quote: str | None = None,
    description: str | None = "조건 설명",
) -> ConditionInput:
    return ConditionInput(
        condition_id=condition_id, field="other", description=description, source_quote=quote
    )


class FakeSource:
    """정해 둔 chunk와 검색 결과를 돌려주는 가짜 색인. 호출을 기록한다."""

    def __init__(
        self,
        chunks: list[Chunk],
        nearest: list[Chunk] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._chunks = chunks
        self._nearest = nearest or []
        self._error = error
        self.searches: list[tuple[list[str], int, float | None]] = []

    def chunks(self, scholarship_id: str, scholarship_version: int) -> list[Chunk]:
        return list(self._chunks)

    def search(self, scholarship_id, scholarship_version, queries, limit, timeout=None):
        self.searches.append((list(queries), limit, timeout))
        if self._error is not None:
            raise self._error
        return [list(self._nearest[:limit]) for _ in queries]


def passages_for(source: FakeSource, *conditions: ConditionInput) -> dict[str, list[Passage]]:
    return select_passages(source, "1001", 2, list(conditions), search_timeout=2.0)


CHUNKS = [
    chunk(0, "2026학년도 장학생 선발 안내"),
    chunk(1, "□ 지원자격 가. 학과장이 추천한 자 나. 평점 3.5 이상"),
    chunk(2, "□ 선발제외대상 - 휴학생 - 타 장학금 수혜자"),
    chunk(3, "□ 제출서류\n- 학과장 추천서 1부", "731", 1),
    chunk(4, "□ 유의사항\n- 허위 서류 제출 시 선발 취소", "731", 2),
]


# ---------- 인용문이 든 chunk ----------


def test_chunk_holding_the_quote_is_included_even_when_the_search_misses_it():
    source = FakeSource(CHUNKS, nearest=[CHUNKS[4]])

    found = passages_for(source, condition(quote="학과장이 추천한 자"))["1"]

    assert [passage.orders for passage in found] == [(1,), (4,)]
    assert found[0].text == CHUNKS[1].text


def test_quote_is_matched_after_cleaning_whitespace():
    source = FakeSource(CHUNKS)

    found = passages_for(source, condition(quote="□ 제출서류  - 학과장   추천서 1부"))["1"]

    # chunk의 줄바꿈과 인용문의 공백이 달라도 같은 글이다.
    assert [passage.orders for passage in found] == [(3,)]
    assert (found[0].document_id, found[0].page) == ("731", 1)


def test_same_quote_in_body_and_attachment_brings_both_places():
    chunks = [
        chunk(0, "가. 학과장이 추천한 자"),
        chunk(1, "지원자격: 학과장이 추천한 자", "731", 1),
        chunk(2, "요약: 학과장이 추천한 자", "731", 2),
    ]

    found = passages_for(FakeSource(chunks), condition(quote="학과장이 추천한 자"))["1"]

    assert [passage.orders for passage in found] == [(0,), (1,)]
    assert len(found) == retrieval.MAX_QUOTE_PASSAGES


# ---------- chunk 경계에 걸친 인용문 ----------


def test_quote_across_two_chunks_brings_them_as_one_passage():
    chunks = [
        chunk(0, "□ 지원자격 가. 직전 학기 평점 3.5 이상인 자로서"),
        chunk(1, "학과장이 추천한 자 나. 소득 8구간 이하"),
        chunk(2, "□ 제출서류"),
    ]
    quote = "평점 3.5 이상인 자로서 학과장이 추천한 자"

    [passage] = passages_for(FakeSource(chunks), condition(quote=quote))["1"]

    assert passage.orders == (0, 1)
    assert passage.text == chunks[0].text + "\n" + chunks[1].text
    assert quote in passage.normalized


def test_chunks_cut_in_the_middle_of_a_word_are_joined_without_a_space():
    # 공백 없는 긴 글은 글자 수로 잘린다. 원문에는 두 chunk 사이에 공백이 없다.
    chunks = [chunk(0, "신청자격은재학생으로서직전학기"), chunk(1, "평점삼점오이상인자로한다")]
    quote = "직전학기평점삼점오이상"

    [passage] = passages_for(FakeSource(chunks), condition(quote=quote))["1"]

    assert passage.text == "신청자격은재학생으로서직전학기평점삼점오이상인자로한다"
    assert quote in passage.normalized


def test_quote_across_three_chunks():
    chunks = [
        chunk(0, "가. 재학생으로서"),
        chunk(1, "평점 3.5 이상이고"),
        chunk(2, "소득 8구간 이하인 자"),
    ]
    quote = "재학생으로서 평점 3.5 이상이고 소득 8구간"

    [passage] = passages_for(FakeSource(chunks), condition(quote=quote))["1"]

    assert passage.orders == (0, 1, 2)
    assert quote in passage.normalized


@pytest.mark.parametrize(
    "chunks",
    [
        # 다른 페이지
        [chunk(0, "가. 재학생으로서", "731", 1), chunk(1, "평점 3.5 이상인 자", "731", 2)],
        # 다른 문서
        [chunk(0, "가. 재학생으로서"), chunk(1, "평점 3.5 이상인 자", "731", 1)],
        # 사이에 다른 chunk가 있다
        [chunk(0, "가. 재학생으로서"), chunk(2, "평점 3.5 이상인 자")],
    ],
)
def test_chunks_that_are_not_neighbours_are_not_joined(chunks):
    found = passages_for(FakeSource(chunks), condition(quote="재학생으로서 평점 3.5 이상인 자"))

    assert found["1"] == []


def test_quote_that_is_nowhere_leaves_only_the_search_results():
    source = FakeSource(CHUNKS, nearest=[CHUNKS[2]])

    found = passages_for(source, condition(quote="공고에 없는 구절"))["1"]

    assert [passage.orders for passage in found] == [(2,)]


# ---------- 벡터 검색과 합치기 ----------


def test_all_conditions_are_searched_in_one_call():
    source = FakeSource(CHUNKS, nearest=[CHUNKS[0]])
    conditions = [
        condition("1", quote="학과장이 추천한 자", description="학과장의 추천을 받은 사람"),
        condition("2", quote=None, description="휴학생이 아닌 사람"),
        condition("3", quote="타 장학금 수혜자", description=None),
    ]

    found = passages_for(source, *conditions)

    assert source.searches == [
        (
            [
                "학과장의 추천을 받은 사람\n학과장이 추천한 자",
                "휴학생이 아닌 사람",
                "타 장학금 수혜자",
            ],
            retrieval.VECTOR_LIMIT,
            2.0,
        )
    ]
    assert set(found) == {"1", "2", "3"}


def test_condition_with_no_text_is_not_searched():
    source = FakeSource(CHUNKS, nearest=[CHUNKS[0]])

    found = passages_for(source, condition("1", quote=None, description="  "))

    assert source.searches == []
    assert found == {"1": []}


def test_passages_have_no_duplicates_and_follow_the_text_order():
    source = FakeSource(CHUNKS, nearest=[CHUNKS[4], CHUNKS[1], CHUNKS[0]])

    found = passages_for(source, condition(quote="학과장이 추천한 자"))["1"]

    assert [passage.orders for passage in found] == [(0,), (1,), (4,)]


def test_chunk_already_inside_a_joined_passage_is_not_added_again():
    chunks = [chunk(0, "가. 재학생으로서"), chunk(1, "평점 3.5 이상인 자"), chunk(2, "□ 제출서류")]
    source = FakeSource(chunks, nearest=[chunks[1], chunks[2]])

    found = passages_for(source, condition(quote="재학생으로서 평점 3.5 이상인 자"))["1"]

    assert [passage.orders for passage in found] == [(0, 1), (2,)]


def test_number_of_passages_is_limited_and_the_quote_passage_is_kept(monkeypatch):
    monkeypatch.setattr(retrieval, "MAX_PASSAGES", 2)
    source = FakeSource(CHUNKS, nearest=[CHUNKS[0], CHUNKS[2], CHUNKS[3]])

    found = passages_for(source, condition(quote="허위 서류 제출 시 선발 취소"))["1"]

    assert [passage.orders for passage in found] == [(0,), (4,)]


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        (EmbeddingError("APITimeoutError"), "APITimeoutError"),
        (RuntimeError(f"검색 실패: {SECRET_TEXT}"), "RuntimeError"),
    ],
)
def test_failed_search_leaves_the_quote_passages(caplog, error, error_type):
    caplog.set_level(logging.INFO, logger=retrieval.__name__)
    source = FakeSource(CHUNKS, error=error)
    conditions = [
        condition("1", quote="학과장이 추천한 자", description=SECRET_TEXT),
        condition("2", quote=None, description=SECRET_TEXT),
    ]

    found = passages_for(source, *conditions)

    assert [passage.orders for passage in found["1"]] == [(1,)]
    assert found["2"] == []
    assert f"errorType={error_type}" in caplog.text
    assert SECRET_TEXT not in caplog.text


def test_no_conditions_no_calls():
    source = FakeSource(CHUNKS)

    assert select_passages(source, "1001", 2, []) == {}
    assert source.searches == []


# ---------- 실제 색인과 함께 ----------


def test_passages_from_a_real_index(tmp_path: Path):
    embedder = FakeEmbedder()
    index = ChromaIndex(tmp_path / "chroma", embedder)
    index.replace("1001", 2, CHUNKS)
    embedder.calls.clear()

    found = select_passages(
        index,
        "1001",
        2,
        [condition("1", quote="학과장이 추천한 자", description="학과장의 추천을 받은 사람")],
        search_timeout=1.5,
    )["1"]

    assert (1,) in [passage.orders for passage in found]
    assert len(found) <= retrieval.MAX_PASSAGES
    # 임베딩 호출은 한 번이고 제한 시간이 전달된다.
    assert len(embedder.calls) == 1
    assert embedder.timeouts[-1] == 1.5
