"""조건 의견 만들기: 색인 → 조각 → LLM(가짜) → 대조 → 응답.

실제 Chroma를 임시 폴더에 열고, 임베딩과 LLM은 가짜를 쓴다(네트워크 없음).
응답이 Backend 검사를 통과하는지, 의견(MET·NOT_MET)이 안전장치를 거치는지, 시간 제한·캐시·
동시 호출이 정한 대로 도는지 확인한다.
"""

import json
import logging
import threading
import time
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.common import config
from src.service import main
from src.service.main import create_app
from src.service.modules.condition_analysis import opinions as opinions_module
from src.service.modules.condition_analysis import setup
from src.service.modules.condition_analysis.chunker import split_sources
from src.service.modules.condition_analysis.evidence import (
    CODE_ONLY_REASON,
    NO_STUDENT_VALUE_REASON,
    PROMPT_VERSION,
    SCHEMA_NAME,
    load_prompt,
)
from src.service.modules.condition_analysis.index import ChromaIndex
from src.service.modules.condition_analysis.opinions import (
    DAILY_LIMIT_REASON,
    DailyCallLimit,
    EvidenceOpinions,
    OpinionCache,
)
from src.service.modules.condition_analysis.schemas import (
    ConditionAnalysisRequest,
    ConditionResult,
    ConditionStatus,
)
from src.service.modules.condition_analysis.service import (
    NO_EVIDENCE_REASON,
    AnalysisUnavailableError,
    ConditionAnalyzer,
)
from src.service.modules.document_analysis.analyzer import SourceAnalyzer
from src.service.modules.document_analysis.llm import LlmErrorKind
from src.service.modules.document_analysis.sources import SourceLoader, normalize_whitespace
from tests.backend_condition_rules import backend_rejection
from tests.condition_fakes import FakeEmbedder
from tests.fakes import WAIT_SECONDS, FakeClock
from tests.llm_fakes import FakeLlmClient, LlmCall, llm_error
from tests.source_fakes import FakeStore, body_source, pdf_source
from tests.test_condition_analyses_api import URL, make_request

OPINIONS_LOGGER = opinions_module.__name__
BODY = (
    "□ 지원자격 가. 학과장이 추천한 자 나. 학자금 지원구간 4구간 이하 또는 차상위계층 "
    "※ 추천서는 학과 사무실에서 발급 □ 선발제외대상 - 휴학생"
)
ATTACHMENT_PAGES = [
    "□ 제출서류\n- 학과장 추천서 1부(소정 양식)",
    "□ 유의사항\n- 지원구간은 2026년 1학기 한국장학재단 산정 결과를 기준으로 한다.",
]
DOCUMENT_IDS = frozenset({"731"})
# make_request()의 두 조건을 가리키는 표지(조건 설명). 사용자 메시지에서 그 조건에만 나온다.
INCOME = "학자금 지원구간 4구간 이하이거나 차상위계층"
RECOMMEND = "학과장의 추천을 받은 사람"
INCOME_REASON = "판단하려면 학자금 지원구간 산정 결과나 차상위계층 여부를 확인해야 해요."
RECOMMEND_REASON = "판단하려면 학과장 추천을 받았는지 확인해야 해요."
MET_REASON = "입력한 학자금 지원구간이 3구간이라 공고의 4구간 이하 기준에 맞는 것으로 보여요."
NOT_MET_REASON = (
    "입력한 학자금 지원구간이 7구간이라 공고의 4구간 이하 기준에 맞지 않을 가능성이 높아요."
)
TODAY = date(2026, 12, 12)
BRACKET_3 = {
    "incomeAssessment": {
        "status": "CALCULATED",
        "year": 2026,
        "semester": 1,
        "scale": "TEN_BRACKETS",
        "bracket": "3",
    }
}
INCOME_QUOTES = (
    "학자금 지원구간 4구간 이하 또는 차상위계층",
    "지원구간은 2026년 1학기 한국장학재단 산정 결과를 기준으로 한다.",
)


def reply(reason: str, *quotes: str, status: str = "NEEDS_REVIEW") -> str:
    return json.dumps(
        {"status": status, "reason": reason, "quotes": list(quotes)}, ensure_ascii=False
    )


INCOME_REPLY = reply(INCOME_REASON, *INCOME_QUOTES)
INCOME_MET_REPLY = reply(MET_REASON, *INCOME_QUOTES, status="MET")
RECOMMEND_REPLY = reply(RECOMMEND_REASON, "학과장이 추천한 자", "※ 추천서는 학과 사무실에서 발급")


def good_llm(**kwargs) -> FakeLlmClient:
    return FakeLlmClient(by_marker={INCOME: [INCOME_REPLY], RECOMMEND: [RECOMMEND_REPLY]}, **kwargs)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def index(tmp_path: Path, embedder: FakeEmbedder) -> ChromaIndex:
    """make_request()의 공고(1024, 버전 3)가 색인된 상태."""
    index = ChromaIndex(tmp_path / "chroma", embedder)
    index.replace(
        "1024", 3, split_sources([body_source(BODY), pdf_source("731", ATTACHMENT_PAGES)])
    )
    embedder.calls.clear()
    embedder.timeouts.clear()
    return index


@pytest.fixture
def make_opinions(index: ChromaIndex):
    """EvidenceOpinions를 만들고, 테스트가 끝나면 작업 스레드를 정리한다."""
    made: list[EvidenceOpinions] = []

    def _make(llm, **kwargs) -> EvidenceOpinions:
        kwargs.setdefault("today", lambda: TODAY)
        made.append(EvidenceOpinions(index, llm, **kwargs))
        return made[-1]

    yield _make
    for opinions in made:
        opinions.shutdown()


def post(index: ChromaIndex, opinions: EvidenceOpinions, request: dict):
    app = create_app(condition_analyze=ConditionAnalyzer(index, opinions=opinions))
    with TestClient(app, follow_redirects=False) as client:
        return client.post(URL, json=request)


def by_id(response) -> dict[str, dict]:
    return {result["conditionId"]: result for result in response.json()["results"]}


def assert_backend_accepts(request: dict, response) -> None:
    rejection = backend_rejection(
        request, response.json(), body=normalize_whitespace(BODY), document_ids=DOCUMENT_IDS
    )
    assert rejection is None, rejection


# ---------- 정상 흐름 ----------


def test_reasons_and_verified_evidence_reach_the_response(index, make_opinions):
    request = make_request()

    response = post(index, make_opinions(good_llm()), request)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "scholarshipId": "1024",
        "scholarshipVersion": 3,
        "results": [
            {
                "conditionId": "58211",
                "status": "NEEDS_REVIEW",
                "reason": INCOME_REASON,
                "evidence": [
                    {
                        "quote": "학자금 지원구간 4구간 이하 또는 차상위계층",
                        "sourceLocation": {"documentId": None, "page": None, "section": None},
                    },
                    {
                        "quote": "지원구간은 2026년 1학기 한국장학재단 산정 결과를 기준으로 한다.",
                        "sourceLocation": {"documentId": "731", "page": 2, "section": None},
                    },
                ],
            },
            {
                "conditionId": "58212",
                "status": "NEEDS_REVIEW",
                "reason": RECOMMEND_REASON,
                "evidence": [
                    {
                        "quote": "학과장이 추천한 자",
                        "sourceLocation": {"documentId": None, "page": None, "section": None},
                    },
                    {
                        "quote": "※ 추천서는 학과 사무실에서 발급",
                        "sourceLocation": {"documentId": None, "page": None, "section": None},
                    },
                ],
            },
        ],
    }
    assert_backend_accepts(request, response)


def test_llm_gets_the_prompt_the_schema_and_one_call_per_condition(index, make_opinions, embedder):
    llm = good_llm()

    post(index, make_opinions(llm), make_request())

    assert len(llm.calls) == 2
    for call in llm.calls:
        assert call.system == load_prompt()
        assert call.schema_name == SCHEMA_NAME
        assert call.json_schema["additionalProperties"] is False
        assert 0 < call.timeout <= opinions_module.CALL_TIMEOUT_SECONDS
        # 조건의 인용문이 든 조각이 항상 들어 있다.
        assert "[조각 1 · 본문]" in call.user
    # 조각 찾기는 요청의 조건 전체를 임베딩 호출 한 번으로 한다.
    assert len(embedder.calls) == 1
    assert len(embedder.calls[0]) == 2
    assert 0 < embedder.timeouts[0] <= opinions_module.SEARCH_TIMEOUT_SECONDS


def test_llm_opinion_reaches_the_response_when_the_student_value_is_there(index, make_opinions):
    llm = FakeLlmClient(by_marker={INCOME: [INCOME_MET_REPLY], RECOMMEND: [RECOMMEND_REPLY]})
    request = make_request(studentProfile=BRACKET_3)

    response = post(index, make_opinions(llm), request)

    assert response.status_code == 200, response.text
    results = by_id(response)
    assert (results["58211"]["status"], results["58211"]["reason"]) == ("MET", MET_REASON)
    assert len(results["58211"]["evidence"]) == 2
    # 학생 정보에 없는 사실(추천)이 필요한 조건은 LLM이 확인 필요로 낸다.
    assert (results["58212"]["status"], results["58212"]["reason"]) == (
        "NEEDS_REVIEW",
        RECOMMEND_REASON,
    )
    assert_backend_accepts(request, response)


def test_not_met_opinion_reaches_the_response(index, make_opinions):
    not_met = reply(NOT_MET_REASON, INCOME_QUOTES[0], status="NOT_MET")
    llm = FakeLlmClient(by_marker={INCOME: [not_met], RECOMMEND: [RECOMMEND_REPLY]})
    request = make_request(studentProfile=BRACKET_3)

    response = post(index, make_opinions(llm), request)

    assert (by_id(response)["58211"]["status"], by_id(response)["58211"]["reason"]) == (
        "NOT_MET",
        NOT_MET_REASON,
    )
    assert_backend_accepts(request, response)


def test_student_values_go_to_the_llm_as_backend_sent_them(index, make_opinions):
    llm = good_llm()
    profile = {**BRACKET_3, "specialEligibility": "NEAR_POOR"}

    response = post(index, make_opinions(llm), make_request(studentProfile=profile))

    assert response.status_code == 200
    for call in llm.calls:
        assert (
            '{"incomeAssessment": {"bracket": "3", "scale": "TEN_BRACKETS", "semester": 1, '
            '"status": "CALCULATED", "year": 2026}, "specialEligibility": "NEAR_POOR"}'
        ) in call.user
        assert "오늘 날짜: 2026-12-12" in call.user
        assert "## 판단 제한" not in call.user


# ---------- 의견의 안전장치 ----------


def test_opinion_without_verified_evidence_is_needs_review(index, make_opinions):
    made_up = reply(MET_REASON, "학자금 지원구간 4구간 이내인 자", status="MET")
    llm = FakeLlmClient(by_marker={INCOME: [made_up], RECOMMEND: [RECOMMEND_REPLY]})
    request = make_request(studentProfile=BRACKET_3)

    response = post(index, make_opinions(llm), request)

    assert by_id(response)["58211"] == {
        "conditionId": "58211",
        "status": "NEEDS_REVIEW",
        "reason": NO_EVIDENCE_REASON,
        "evidence": [],
    }
    assert_backend_accepts(request, response)


@pytest.mark.parametrize(
    "profile",
    [
        {},
        {"incomeAssessment": None, "specialEligibility": None},
        {
            "incomeAssessment": {"status": "NOT_CALCULATED", "bracket": None},
            "specialEligibility": "UNKNOWN",
        },
    ],
)
def test_opinion_without_a_student_value_is_needs_review(index, make_opinions, profile):
    llm = FakeLlmClient(by_marker={INCOME: [INCOME_MET_REPLY], RECOMMEND: [RECOMMEND_REPLY]})
    request = make_request(studentProfile=profile)

    response = post(index, make_opinions(llm), request)

    result = by_id(response)["58211"]
    assert (result["status"], result["reason"]) == ("NEEDS_REVIEW", NO_STUDENT_VALUE_REASON)
    # 근거는 그대로 보여 준다.
    assert [item["quote"] for item in result["evidence"]] == list(INCOME_QUOTES)
    # LLM에도 판단하지 말라고 알렸다.
    assert all(
        "## 판단 제한\n이 조건을 판단할 학생 정보가 없다." in call.user for call in llm.calls
    )
    assert_backend_accepts(request, response)


@pytest.mark.parametrize(
    ("field", "profile"),
    [
        ("department", {"departmentCode": "CS-01"}),
        ("residenceAddress", {"residence": {"status": "REGISTERED", "sidoCode": "41"}}),
    ],
)
def test_code_only_fields_are_never_judged(index, make_opinions, field, profile):
    llm = FakeLlmClient([reply(MET_REASON, "학과장이 추천한 자", status="MET")])
    conditions = [
        {
            "conditionId": "9",
            "field": field,
            "description": "대상 학과 또는 지역",
            "sourceQuote": "학과장이 추천한 자",
        }
    ]
    request = make_request(studentProfile=profile, conditions=conditions)

    response = post(index, make_opinions(llm), request)

    result = by_id(response)["9"]
    assert (result["status"], result["reason"]) == ("NEEDS_REVIEW", CODE_ONLY_REASON)
    assert result["evidence"]
    assert "## 판단 제한\n이 조건은 MET이나 NOT_MET으로 판단하지 않는다." in llm.calls[0].user
    assert_backend_accepts(request, response)


def test_guidance_from_the_llm_is_kept_for_code_only_fields(index, make_opinions):
    guidance = "판단하려면 공고의 대상 학과에 본인 학과가 있는지 확인해야 해요."
    llm = FakeLlmClient([reply(guidance, "학과장이 추천한 자")])
    conditions = [
        {
            "conditionId": "9",
            "field": "department",
            "description": "대상 학과",
            "sourceQuote": "학과장이 추천한 자",
        }
    ]
    request = make_request(studentProfile={"departmentCode": "CS-01"}, conditions=conditions)

    response = post(index, make_opinions(llm), request)

    assert (by_id(response)["9"]["status"], by_id(response)["9"]["reason"]) == (
        "NEEDS_REVIEW",
        guidance,
    )


# ---------- 근거 대조 ----------


def test_quote_that_is_not_in_the_notice_is_dropped(index, make_opinions):
    llm = FakeLlmClient(
        by_marker={
            INCOME: [INCOME_REPLY],
            RECOMMEND: [
                reply(RECOMMEND_REASON, "학과장 또는 지도교수가 추천한 자", "학과장이 추천한 자")
            ],
        }
    )
    request = make_request()

    response = post(index, make_opinions(llm), request)

    assert [item["quote"] for item in by_id(response)["58212"]["evidence"]] == [
        "학과장이 추천한 자"
    ]
    assert_backend_accepts(request, response)


def test_condition_with_no_verified_quote_gets_the_fixed_reason(index, make_opinions):
    llm = FakeLlmClient(
        by_marker={
            INCOME: [INCOME_REPLY],
            RECOMMEND: [reply(RECOMMEND_REASON, "학과장 또는 지도교수가 추천한 자")],
        }
    )
    request = make_request()

    response = post(index, make_opinions(llm), request)

    assert response.status_code == 200
    assert by_id(response)["58212"] == {
        "conditionId": "58212",
        "status": "NEEDS_REVIEW",
        "reason": NO_EVIDENCE_REASON,
        "evidence": [],
    }
    assert by_id(response)["58211"]["evidence"]
    assert_backend_accepts(request, response)


def test_quote_across_a_chunk_boundary_is_given_with_its_neighbour(tmp_path, make_opinions):
    # 공백 없이 길게 이어진 글은 글자 수로 잘린다. 인용문이 그 자리에 걸쳐 있다.
    long_text = "가" * 1190 + "신청자격은재학생으로서직전학기평점삼점오이상인자로한다"
    index = ChromaIndex(tmp_path / "long", FakeEmbedder())
    chunks = split_sources([body_source(long_text)])
    index.replace("1024", 3, chunks)
    quote = "재학생으로서직전학기평점삼점오이상"
    assert len(chunks) == 2
    assert not any(quote in chunk.text for chunk in chunks)
    request = make_request(
        conditions=[
            {"conditionId": "1", "field": "other", "description": "평점 조건", "sourceQuote": quote}
        ]
    )
    llm = FakeLlmClient([reply("직전 학기 평점 기준이 있습니다. 성적을 확인해 주세요.", quote)])
    opinions = EvidenceOpinions(index, llm)
    try:
        response = post(index, opinions, request)
    finally:
        opinions.shutdown()

    assert response.status_code == 200, response.text
    assert [item["quote"] for item in by_id(response)["1"]["evidence"]] == [quote]
    # Backend가 대조하는 본문에 그 구절이 그대로 있다.
    assert backend_rejection(request, response.json(), body=long_text) is None


# ---------- 실패 ----------


@pytest.mark.parametrize(
    "outcome",
    [
        llm_error(LlmErrorKind.TIMEOUT),
        llm_error(LlmErrorKind.RATE_LIMIT, 429),
        RuntimeError("예상하지 못한 오류"),
        "JSON이 아닌 출력",
        '{"status": "NEEDS_REVIEW", "reason": "", "quotes": ["학과장이 추천한 자"]}',
        '{"status": "충족", "reason": "이유예요.", "quotes": ["학과장이 추천한 자"]}',
        '{"reason": "이유예요.", "quotes": ["학과장이 추천한 자"]}',
    ],
)
def test_one_failed_condition_does_not_lose_the_others(index, make_opinions, outcome):
    llm = FakeLlmClient(by_marker={INCOME: [INCOME_REPLY], RECOMMEND: [outcome]})
    request = make_request()

    response = post(index, make_opinions(llm), request)

    assert response.status_code == 200, response.text
    results = by_id(response)
    assert results["58211"]["reason"] == INCOME_REASON
    assert (results["58212"]["reason"], results["58212"]["evidence"]) == (NO_EVIDENCE_REASON, [])
    assert_backend_accepts(request, response)
    # 재시도하지 않는다.
    assert len(llm.calls) == 2


def test_all_conditions_failing_is_503(index, make_opinions):
    llm = FakeLlmClient([llm_error(LlmErrorKind.SERVER, 500)])

    response = post(index, make_opinions(llm), make_request())

    assert response.status_code == 503
    assert response.json() == {"detail": "analysis unavailable"}


def test_failed_search_still_uses_the_chunk_holding_the_quote(index, make_opinions, embedder):
    embedder.fail = True
    llm = good_llm()
    conditions = make_request()["conditions"] + [
        {
            "conditionId": "3",
            "field": "other",
            "description": "인용문 없는 조건",
            "sourceQuote": None,
        }
    ]
    request = make_request(conditions=conditions)

    response = post(index, make_opinions(llm), request)

    assert response.status_code == 200, response.text
    results = by_id(response)
    assert results["58211"]["evidence"][0]["quote"] == "학자금 지원구간 4구간 이하 또는 차상위계층"
    assert results["58212"]["evidence"]
    # 인용문도 검색 결과도 없는 조건은 LLM을 부르지 않고 근거 없음으로 둔다.
    assert (results["3"]["reason"], results["3"]["evidence"]) == (NO_EVIDENCE_REASON, [])
    assert len(llm.calls) == 2
    assert_backend_accepts(request, response)


def test_failed_results_are_not_cached(index, make_opinions):
    llm = FakeLlmClient(
        by_marker={
            INCOME: [INCOME_REPLY],
            RECOMMEND: [llm_error(LlmErrorKind.TIMEOUT), RECOMMEND_REPLY],
        }
    )
    opinions = make_opinions(llm)

    first = post(index, opinions, make_request())
    second = post(index, opinions, make_request())

    assert by_id(first)["58212"]["evidence"] == []
    assert by_id(second)["58212"]["reason"] == RECOMMEND_REASON
    # 두 번째 요청은 실패했던 조건만 다시 부른다.
    assert len(llm.calls) == 3


# ---------- 시간 제한 ----------


def test_response_does_not_wait_for_a_slow_condition(index, make_opinions):
    release = threading.Event()

    def hold_recommend(call: LlmCall) -> None:
        if RECOMMEND in call.user:
            assert release.wait(WAIT_SECONDS)

    llm = good_llm(on_call=hold_recommend)
    opinions = make_opinions(llm, budget_seconds=1.0)
    request = make_request()
    try:
        started = time.monotonic()
        response = post(index, opinions, request)
        elapsed = time.monotonic() - started

        assert response.status_code == 200, response.text
        assert elapsed < 3.0
        results = by_id(response)
        assert results["58211"]["reason"] == INCOME_REASON
        assert (results["58212"]["reason"], results["58212"]["evidence"]) == (
            NO_EVIDENCE_REASON,
            [],
        )
        assert_backend_accepts(request, response)
    finally:
        release.set()

    # 늦게 끝난 호출의 결과는 캐시에 들어가 다음 요청이 바로 쓴다.
    deadline = time.monotonic() + WAIT_SECONDS
    while len(opinions._cache) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    again = post(index, opinions, request)

    assert by_id(again)["58212"]["reason"] == RECOMMEND_REASON
    assert len(llm.calls) == 2


def test_all_conditions_running_out_of_time_is_503(index, make_opinions):
    release = threading.Event()
    llm = good_llm(on_call=lambda call: release.wait(WAIT_SECONDS))
    try:
        response = post(index, make_opinions(llm, budget_seconds=0.6), make_request())
    finally:
        release.set()

    assert response.status_code == 503


def test_llm_is_not_called_when_no_time_is_left(index, make_opinions):
    llm = good_llm()

    response = post(index, make_opinions(llm, budget_seconds=0.0), make_request())

    assert response.status_code == 503
    assert llm.calls == []


class SlowIndex:
    """색인을 확인하는 데 시간이 걸리는 색인(색인 적재가 잠금을 잡고 있을 때). 시계만 넘긴다."""

    def __init__(self, index: ChromaIndex, clock: FakeClock, seconds: float) -> None:
        self._index = index
        self._clock = clock
        self.seconds = seconds

    def has(self, scholarship_id: str, scholarship_version: int) -> bool:
        self._clock.advance(self.seconds)
        return self._index.has(scholarship_id, scholarship_version)


def ask(index, opinions, clock: FakeClock, request: dict):
    analyzer = ConditionAnalyzer(index, opinions=opinions, clock=clock)
    return analyzer(ConditionAnalysisRequest.model_validate(request))


def test_time_spent_checking_the_index_is_taken_from_the_request_budget(
    index, make_opinions, embedder
):
    # 요청의 8초는 색인을 확인하기 전부터 센다. 확인에 6.5초를 썼으면 검색과 LLM에는 1.5초만 준다.
    clock = FakeClock()
    llm = good_llm()
    opinions = make_opinions(llm, clock=clock)

    response = ask(SlowIndex(index, clock, 6.5), opinions, clock, make_request())

    assert len(response.results) == 2
    assert embedder.timeouts == [1.5]
    assert [call.timeout for call in llm.calls] == [1.5, 1.5]


class SlowSource:
    """chunk를 꺼내는 데 시간이 걸리는 색인. 시계만 넘긴다."""

    def __init__(self, index: ChromaIndex, clock: FakeClock, seconds: float) -> None:
        self._index = index
        self._clock = clock
        self._seconds = seconds

    def chunks(self, scholarship_id: str, scholarship_version: int):
        self._clock.advance(self._seconds)
        return self._index.chunks(scholarship_id, scholarship_version)

    def search(self, *args, **kwargs):
        return self._index.search(*args, **kwargs)


def test_time_spent_reading_the_chunks_is_also_taken_from_the_search_time(index, embedder):
    # 색인 확인에 5초, chunk를 꺼내는 데 2초를 썼다. 검색(임베딩)과 LLM에는 남은 1초만 준다.
    clock = FakeClock()
    llm = good_llm()
    opinions = EvidenceOpinions(
        SlowSource(index, clock, 2.0), llm, clock=clock, today=lambda: TODAY
    )
    try:
        response = ask(SlowIndex(index, clock, 5.0), opinions, clock, make_request())
    finally:
        opinions.shutdown()

    assert len(response.results) == 2
    assert embedder.timeouts == [1.0]
    assert [call.timeout for call in llm.calls] == [1.0, 1.0]


def test_search_gets_its_own_limit_when_plenty_of_time_is_left(index, make_opinions, embedder):
    clock = FakeClock()
    opinions = make_opinions(good_llm(), clock=clock)

    ask(SlowIndex(index, clock, 1.0), opinions, clock, make_request())

    assert embedder.timeouts == [opinions_module.SEARCH_TIMEOUT_SECONDS]


def test_nothing_is_searched_or_asked_when_the_index_check_used_the_budget(
    index, make_opinions, embedder
):
    clock = FakeClock()
    llm = good_llm()
    opinions = make_opinions(llm, clock=clock)

    with pytest.raises(AnalysisUnavailableError):
        ask(SlowIndex(index, clock, 7.8), opinions, clock, make_request())

    # 남은 0.2초로는 LLM을 부를 수 없다. 조각도 찾지 않는다(임베딩 호출 없음).
    assert llm.calls == []
    assert embedder.calls == []


def test_cached_answers_are_returned_even_when_the_budget_is_used_up(
    index, make_opinions, embedder
):
    clock = FakeClock()
    llm = good_llm()
    opinions = make_opinions(llm, clock=clock)
    slow = SlowIndex(index, clock, 0.0)
    first = ask(slow, opinions, clock, make_request())
    embedder.calls.clear()

    slow.seconds = 30.0
    again = ask(slow, opinions, clock, make_request())

    assert again == first
    assert len(llm.calls) == 2
    assert embedder.calls == []


def test_time_already_spent_can_be_given_to_the_opinions_directly(index, make_opinions, embedder):
    llm = good_llm()
    opinions = make_opinions(llm, clock=FakeClock())
    request = ConditionAnalysisRequest.model_validate(make_request())

    assert opinions(request, 7.9) == {}
    assert llm.calls == []
    assert len(opinions(request)) == 2
    assert embedder.timeouts == [opinions_module.SEARCH_TIMEOUT_SECONDS]


def test_log_counts_conditions_that_ran_out_of_time_before_the_search(index, make_opinions, caplog):
    caplog.set_level(logging.INFO)
    opinions = make_opinions(good_llm(), clock=FakeClock())

    opinions(ConditionAnalysisRequest.model_validate(make_request()), 8.0)

    [line] = [
        record.getMessage()
        for record in caplog.records
        if record.name == OPINIONS_LOGGER and record.getMessage().startswith("조건 의견 ")
    ]
    assert "llmCalls=0 answered=0 unfinished=0 limited=0 errors=no_time:2 " in line


def test_call_timeout_shrinks_to_the_time_left(index, make_opinions):
    llm = good_llm()

    post(index, make_opinions(llm, budget_seconds=2.0), make_request())

    assert len(llm.calls) == 2
    assert all(0 < call.timeout <= 2.0 for call in llm.calls)


def test_no_more_than_the_limit_of_calls_run_at_once(index, make_opinions):
    lock = threading.Lock()
    running = 0
    peak = 0

    def track(call: LlmCall) -> None:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.05)
        with lock:
            running -= 1

    llm = FakeLlmClient([reply(RECOMMEND_REASON, "학과장이 추천한 자")], on_call=track)
    conditions = [
        {
            "conditionId": str(number),
            "field": "other",
            "description": f"{number}번 조건",
            "sourceQuote": "학과장이 추천한 자",
        }
        for number in range(20)
    ]
    request = make_request(conditions=conditions)

    response = post(index, make_opinions(llm), request)

    assert response.status_code == 200, response.text
    assert len(response.json()["results"]) == 20
    assert all(result["evidence"] for result in response.json()["results"])
    assert 1 < peak <= opinions_module.MAX_CONCURRENT_CALLS
    assert_backend_accepts(request, response)


# ---------- 캐시 ----------


def test_same_request_again_calls_neither_the_llm_nor_the_embedder(index, make_opinions, embedder):
    llm = good_llm()
    opinions = make_opinions(llm)

    first = post(index, opinions, make_request())
    second = post(index, opinions, make_request())

    assert second.json() == first.json()
    assert len(llm.calls) == 2
    assert len(embedder.calls) == 1


def test_another_student_with_other_values_is_asked_again(index, make_opinions):
    llm = good_llm()
    opinions = make_opinions(llm)

    post(index, opinions, make_request(studentProfile={"specialEligibility": "NONE"}))
    other = post(index, opinions, make_request(studentProfile={"specialEligibility": "NEAR_POOR"}))

    assert other.status_code == 200
    # 학생 값이 다르면 의견도 다를 수 있다. 캐시를 쓰지 않는다.
    assert len(llm.calls) == 4


def test_same_values_in_another_key_order_reuse_the_result(index, make_opinions):
    llm = good_llm()
    opinions = make_opinions(llm)
    income = BRACKET_3["incomeAssessment"]

    post(index, opinions, make_request(studentProfile={"grade": 3, "incomeAssessment": income}))
    post(
        index,
        opinions,
        make_request(
            studentProfile={"incomeAssessment": dict(reversed(income.items())), "grade": 3}
        ),
    )

    assert len(llm.calls) == 2


def test_result_is_asked_again_on_another_day(index, make_opinions):
    llm = good_llm()
    days = [date(2026, 12, 12), date(2026, 12, 13)]
    opinions = make_opinions(llm, today=lambda: days[0])

    post(index, opinions, make_request())
    days.pop(0)
    post(index, opinions, make_request())

    # 나이처럼 날짜에 달린 의견이 있어 날짜가 바뀌면 다시 묻는다.
    assert len(llm.calls) == 4
    assert "오늘 날짜: 2026-12-13" in llm.calls[-1].user


def test_downgraded_and_no_evidence_answers_are_cached_too(index, make_opinions):
    # LLM이 정상으로 답한 결과다. 코드가 내렸거나 근거가 없어도 같은 입력이면 다시 묻지 않는다.
    made_up = reply(RECOMMEND_REASON, "공고에 없는 구절")
    llm = FakeLlmClient(by_marker={INCOME: [INCOME_MET_REPLY], RECOMMEND: [made_up]})
    opinions = make_opinions(llm)

    first = post(index, opinions, make_request(studentProfile={}))
    second = post(index, opinions, make_request(studentProfile={}))

    assert by_id(first)["58211"]["reason"] == NO_STUDENT_VALUE_REASON
    assert by_id(first)["58212"]["reason"] == NO_EVIDENCE_REASON
    assert second.json() == first.json()
    assert len(llm.calls) == 2


@pytest.mark.parametrize(
    "changed",
    [
        {
            "conditions": [
                {
                    "conditionId": "58212",
                    "field": "other",
                    "description": RECOMMEND + " (수정)",
                    "sourceQuote": "학과장이 추천한 자",
                }
            ]
        },
        {"scholarshipVersion": 3, "studentProfile": {"grade": 2}},
    ],
)
def test_changed_condition_text_or_profile_is_asked_again(index, make_opinions, changed):
    llm = FakeLlmClient([RECOMMEND_REPLY])
    opinions = make_opinions(llm)
    post(index, opinions, make_request())
    calls = len(llm.calls)

    post(index, opinions, make_request(**changed))

    assert len(llm.calls) > calls


def test_only_conditions_missing_from_the_cache_are_asked(index, make_opinions):
    llm = good_llm()
    opinions = make_opinions(llm)
    conditions = make_request()["conditions"]
    post(index, opinions, make_request(conditions=conditions[:1]))

    response = post(index, opinions, make_request())

    assert [RECOMMEND in call.user for call in llm.calls] == [False, True]
    assert by_id(response)["58211"]["reason"] == INCOME_REASON


def test_cache_drops_the_entry_unused_for_the_longest():
    cache = OpinionCache(max_entries=2)
    results = {
        name: ConditionResult(
            condition_id=name, status=ConditionStatus.NEEDS_REVIEW, reason="이유", evidence=[]
        )
        for name in "abc"
    }
    cache.put("a", results["a"])
    cache.put("b", results["b"])
    assert cache.get("a") is results["a"]  # a를 방금 썼다

    cache.put("c", results["c"])

    assert len(cache) == 2
    assert cache.get("b") is None
    assert cache.get("a") is results["a"]
    assert cache.get("c") is results["c"]


# ---------- 직접 부르기, 로그 ----------


def test_opinions_hold_only_the_conditions_that_were_answered(index, make_opinions):
    llm = FakeLlmClient(
        by_marker={INCOME: [INCOME_REPLY], RECOMMEND: [llm_error(LlmErrorKind.TIMEOUT)]}
    )
    request = ConditionAnalysisRequest.model_validate(make_request())

    answered = make_opinions(llm)(request)

    assert set(answered) == {"58211"}
    assert answered["58211"].status is ConditionStatus.NEEDS_REVIEW


def test_log_has_counts_but_no_texts_or_student_values(index, make_opinions, caplog):
    caplog.set_level(logging.INFO)
    hallucinated = reply(
        MET_REASON, *INCOME_QUOTES, "학자금 지원구간 4구간 이내인 자", status="MET"
    )
    llm = FakeLlmClient(
        by_marker={INCOME: [hallucinated], RECOMMEND: [llm_error(LlmErrorKind.TIMEOUT)]}
    )
    profile = {
        "incomeAssessment": {**BRACKET_3["incomeAssessment"], "bracket": "9"},
        "specialEligibility": "NEAR_POOR",
    }

    post(index, make_opinions(llm), make_request(studentProfile=profile))

    [record] = [record for record in caplog.records if record.name == OPINIONS_LOGGER]
    message = record.getMessage()
    assert "scholarshipId=1024 version=3 conditions=2 cached=0 llmCalls=2 answered=1" in message
    assert "errors=timeout:1" in message
    assert "met=1 notMet=0 needsReview=0 downgraded=0" in message
    assert "droppedQuotes=not_in_passages:1" in message
    assert f"model=fake-model prompt={PROMPT_VERSION}" in message
    secrets = (
        INCOME,
        RECOMMEND,
        "학과장이 추천한 자",
        MET_REASON,
        "NEAR_POOR",
        "CALCULATED",
        '"bracket"',
        "incomeAssessment",
        BODY[:20],
    )
    for secret in secrets:
        assert secret not in caplog.text


# ---------- 하루 호출 상한 ----------

KOREA = timezone(timedelta(hours=9))


class KoreaClock:
    """테스트가 움직이는 한국 시간."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def late_evening() -> KoreaClock:
    return KoreaClock(datetime(2026, 12, 12, 23, 59, 30, tzinfo=KOREA))


def limit_logs(caplog) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == OPINIONS_LOGGER and "한도 도달" in record.getMessage()
    ]


def test_daily_limit_allows_that_many_calls_then_refuses():
    limit = DailyCallLimit(3, late_evening())

    assert [limit.take() for _ in range(5)] == [True, True, True, False, False]
    assert limit.calls == 3
    assert limit.exhausted() is True


def test_daily_limit_starts_again_at_midnight_in_korea():
    clock = late_evening()
    limit = DailyCallLimit(2, clock)
    assert [limit.take(), limit.take(), limit.take()] == [True, True, False]

    clock.now = datetime(2026, 12, 13, 0, 0, 0, tzinfo=KOREA)

    assert limit.exhausted() is False
    assert limit.calls == 0
    assert limit.take() is True


def test_daily_limit_counts_in_korea_time_not_utc():
    # UTC로는 같은 날(12/12 15:00 전후)이지만 한국 시간으로는 날이 바뀐다.
    clock = KoreaClock(datetime(2026, 12, 12, 14, 59, tzinfo=UTC).astimezone(KOREA))
    limit = DailyCallLimit(1, clock)
    assert [limit.take(), limit.take()] == [True, False]

    clock.now = datetime(2026, 12, 12, 15, 0, tzinfo=UTC).astimezone(KOREA)

    assert limit.take() is True


@pytest.mark.parametrize("configured", [0, -3])
def test_daily_limit_of_zero_or_less_never_allows_a_call(configured):
    limit = DailyCallLimit(configured, late_evening())

    assert limit.exhausted() is True
    assert limit.take() is False
    assert limit.calls == 0


def test_daily_limit_is_not_passed_when_many_threads_take_at_once():
    limit = DailyCallLimit(20, late_evening())
    taken: list[bool] = []
    start = threading.Barrier(50)

    def take() -> None:
        start.wait(timeout=WAIT_SECONDS)
        taken.append(limit.take())

    threads = [threading.Thread(target=take) for _ in range(50)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=WAIT_SECONDS)

    assert taken.count(True) == 20
    assert limit.calls == 20


def test_reaching_the_limit_is_logged_once_a_day_with_the_time_and_the_count(caplog):
    caplog.set_level(logging.INFO)
    clock = late_evening()
    limit = DailyCallLimit(2, clock)

    for _ in range(4):
        limit.take()
    limit.exhausted()

    [record] = limit_logs(caplog)
    assert record.levelno == logging.WARNING
    assert record.getMessage() == (
        "조건 의견 하루 LLM 호출 한도 도달 date=2026-12-12 reachedAt=23:59:30 calls=2 limit=2"
    )

    clock.now = datetime(2026, 12, 13, 9, 5, 7, tzinfo=KOREA)
    for _ in range(3):
        limit.take()

    assert [record.getMessage() for record in limit_logs(caplog)][1:] == [
        "조건 의견 하루 LLM 호출 한도 도달 date=2026-12-13 reachedAt=09:05:07 calls=2 limit=2"
    ]


def test_conditions_past_the_limit_get_the_fixed_reason_without_an_llm_call(index, make_opinions):
    llm = good_llm()
    request = make_request()

    response = post(
        index, make_opinions(llm, call_limit=DailyCallLimit(1, late_evening())), request
    )

    assert response.status_code == 200, response.text
    assert len(llm.calls) == 1
    limited = [r for r in response.json()["results"] if r["reason"] == DAILY_LIMIT_REASON]
    answered = [r for r in response.json()["results"] if r["reason"] != DAILY_LIMIT_REASON]
    assert [(r["status"], r["evidence"]) for r in limited] == [("NEEDS_REVIEW", [])]
    assert [r["reason"] for r in answered] in ([INCOME_REASON], [RECOMMEND_REASON])
    assert answered[0]["evidence"]
    assert DAILY_LIMIT_REASON == "오늘 AI 의견 생성 한도에 도달했어요. 원문을 직접 확인해 주세요."
    assert_backend_accepts(request, response)


def test_every_condition_past_the_limit_is_200_not_503(index, make_opinions, embedder):
    llm = good_llm()
    request = make_request()

    response = post(
        index, make_opinions(llm, call_limit=DailyCallLimit(0, late_evening())), request
    )

    assert response.status_code == 200, response.text
    assert [(r["status"], r["reason"], r["evidence"]) for r in response.json()["results"]] == [
        ("NEEDS_REVIEW", DAILY_LIMIT_REASON, []),
        ("NEEDS_REVIEW", DAILY_LIMIT_REASON, []),
    ]
    # LLM도, 조각을 찾는 임베딩도 부르지 않는다.
    assert llm.calls == []
    assert embedder.calls == []
    assert_backend_accepts(request, response)


def test_limited_results_are_not_cached_and_are_asked_again_the_next_day(index, make_opinions):
    llm = good_llm()
    clock = late_evening()
    opinions = make_opinions(llm, call_limit=DailyCallLimit(2, clock))
    other_student = make_request(studentProfile=BRACKET_3)
    post(index, opinions, make_request())
    assert len(llm.calls) == 2

    same_day = post(index, opinions, other_student)
    clock.now = datetime(2026, 12, 13, 0, 0, 1, tzinfo=KOREA)
    next_day = post(index, opinions, other_student)

    assert {r["reason"] for r in same_day.json()["results"]} == {DAILY_LIMIT_REASON}
    assert next_day.status_code == 200
    assert {r["reason"] for r in next_day.json()["results"]} == {INCOME_REASON, RECOMMEND_REASON}
    assert len(llm.calls) == 4


def test_condition_limited_in_the_middle_of_a_request_is_asked_again_the_next_day(
    index, make_opinions
):
    llm = good_llm()
    clock = late_evening()
    opinions = make_opinions(llm, call_limit=DailyCallLimit(1, clock))
    first = post(index, opinions, make_request())
    assert DAILY_LIMIT_REASON in {r["reason"] for r in first.json()["results"]}

    clock.now = datetime(2026, 12, 13, 0, 0, 1, tzinfo=KOREA)
    next_day = post(index, opinions, make_request())

    # 답을 받은 조건은 캐시에서 오고, 상한에 걸렸던 조건만 다시 묻는다.
    assert {r["reason"] for r in next_day.json()["results"]} == {INCOME_REASON, RECOMMEND_REASON}
    assert len(llm.calls) == 2


def test_cached_answers_are_served_after_the_limit_is_reached(index, make_opinions, embedder):
    llm = good_llm()
    opinions = make_opinions(llm, call_limit=DailyCallLimit(2, late_evening()))
    first = post(index, opinions, make_request())
    embedder.calls.clear()

    again = post(index, opinions, make_request())

    assert again.status_code == 200
    assert again.json() == first.json()
    assert {r["reason"] for r in again.json()["results"]} == {INCOME_REASON, RECOMMEND_REASON}
    assert len(llm.calls) == 2
    assert embedder.calls == []


def test_only_the_conditions_missing_from_the_cache_hit_the_limit(index, make_opinions):
    llm = good_llm()
    opinions = make_opinions(llm, call_limit=DailyCallLimit(1, late_evening()))
    one_condition = make_request()
    one_condition["conditions"] = one_condition["conditions"][:1]
    post(index, opinions, one_condition)

    response = post(index, opinions, make_request())

    results = by_id(response)
    assert response.status_code == 200
    assert results["58211"]["reason"] == INCOME_REASON
    assert results["58212"]["reason"] == DAILY_LIMIT_REASON
    assert len(llm.calls) == 1


def test_failed_calls_count_toward_the_limit(index, make_opinions):
    llm = FakeLlmClient([llm_error(LlmErrorKind.TIMEOUT)])
    opinions = make_opinions(llm, call_limit=DailyCallLimit(2, late_evening()))

    failed = post(index, opinions, make_request())
    after = post(index, opinions, make_request())

    # 부른 호출이 전부 실패하면 503, 상한에 닿은 뒤에는 부르지 않고 200이다.
    assert failed.status_code == 503
    assert after.status_code == 200
    assert {r["reason"] for r in after.json()["results"]} == {DAILY_LIMIT_REASON}
    assert len(llm.calls) == 2


def test_no_limit_is_applied_when_none_is_given(index, make_opinions):
    llm = good_llm()
    opinions = make_opinions(llm)

    for bracket in ("1", "2", "3"):
        profile = {"incomeAssessment": {**BRACKET_3["incomeAssessment"], "bracket": bracket}}
        response = post(index, opinions, make_request(studentProfile=profile))
        assert DAILY_LIMIT_REASON not in {r["reason"] for r in response.json()["results"]}

    assert len(llm.calls) == 6


def test_log_counts_the_limited_conditions_and_names_no_text(index, make_opinions, caplog):
    caplog.set_level(logging.INFO)
    opinions = make_opinions(good_llm(), call_limit=DailyCallLimit(1, late_evening()))

    post(index, opinions, make_request(studentProfile=BRACKET_3))
    post(index, opinions, make_request())

    messages = [r.getMessage() for r in caplog.records if r.name == OPINIONS_LOGGER]
    opinion_lines = [
        message for message in messages if message.startswith("조건 의견 scholarshipId")
    ]
    assert "cached=0 llmCalls=1 answered=1 unfinished=0 limited=1" in opinion_lines[0]
    assert "cached=0 llmCalls=0 answered=0 unfinished=0 limited=2" in opinion_lines[1]
    assert len(limit_logs(caplog)) == 1
    for message in messages:
        for secret in (INCOME, RECOMMEND, DAILY_LIMIT_REASON, "CALCULATED", "incomeAssessment"):
            assert secret not in message


# ---------- 서버 조립 ----------


def test_default_app_answers_with_evidence_after_document_analysis(monkeypatch, tmp_path: Path):
    llm = good_llm()
    stopped = []
    monkeypatch.setattr(config, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "LLM_MODEL", "extraction-model")
    monkeypatch.setattr(config, "CONDITION_LLM_MODEL", "opinion-model")
    monkeypatch.setattr(config, "CONDITION_LLM_REASONING_EFFORT", "low")
    monkeypatch.setattr(config, "CONDITION_DAILY_LLM_CALL_LIMIT", 77)
    limits = []
    real_limit = main.DailyCallLimit
    monkeypatch.setattr(
        main, "DailyCallLimit", lambda limit: limits.append(limit) or real_limit(limit)
    )
    built = []
    monkeypatch.setattr(setup, "OpenAiEmbedder", lambda model: FakeEmbedder(model=model))

    def fake_llm_client(provider, model, effort):
        built.append((provider, model, effort))
        return llm

    monkeypatch.setattr(main, "build_llm_client", fake_llm_client)
    # 서버용 분석기는 S3와 LLM을 쓴다. 본문만 읽는 분석기로 바꿔 연결만 본다.
    monkeypatch.setattr(
        main,
        "build_default_analyzer",
        lambda on_sources=None: SourceAnalyzer(
            SourceLoader(lambda: FakeStore()), on_sources=on_sources
        ),
    )
    real_shutdown = EvidenceOpinions.shutdown

    def recording_shutdown(self):
        stopped.append(True)
        real_shutdown(self)

    monkeypatch.setattr(EvidenceOpinions, "shutdown", recording_shutdown)
    request = make_request()
    document_request = {
        "scholarshipId": "1024",
        "scholarshipVersion": 3,
        "sourceText": BODY,
        "documents": [],
    }

    with TestClient(main.build_default_app()) as client:
        before = client.post(URL, json=request)
        accepted = client.post("/api/ai/document-analyses", json=document_request)
        assert accepted.status_code == 202, accepted.text
        assert client.app.state.analysis_jobs.wait(accepted.json()["analysisId"], WAIT_SECONDS)
        deadline = time.monotonic() + WAIT_SECONDS
        while client.post(URL, json=request).status_code == 404 and time.monotonic() < deadline:
            time.sleep(0.01)
        after = client.post(URL, json=request)

    assert before.status_code == 404
    assert after.status_code == 200, after.text
    assert by_id(after)["58212"]["evidence"][0]["quote"] == "학과장이 추천한 자"
    assert backend_rejection(request, after.json(), body=normalize_whitespace(BODY)) is None
    assert stopped == [True]
    # 조건 의견은 따로 정한 모델 설정을 쓴다.
    assert built == [("openai", "opinion-model", "low")]
    # 하루 호출 상한은 설정값으로 만든다.
    assert limits == [77]
