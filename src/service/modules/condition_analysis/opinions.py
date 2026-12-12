"""요청 하나의 조건들에 대한 의견(이유와 근거)을 만든다.

요청 → 캐시 확인 → 조각 고르기(임베딩 호출 1번) → 조건마다 LLM 호출(동시에 여러 개) → 대조

- 시간: 요청 하나는 REQUEST_BUDGET_SECONDS 안에 끝낸다. Backend는 학생 분석 작업 하나 전체에
  30초를 쓰고, 그 안에서 공고마다 이 API를 차례로 부른다. 한 공고가 오래 걸리면 뒤의 공고가
  의견 없이 넘어간다. 시간 안에 끝나지 않은 조건은 의견 없이 돌려준다(분석기가 "근거 없음"으로
  채운다).
- 캐시: 판정이 꺼져 있는 동안 결과는 공고·조건·학생 정보 항목의 이름에만 달려 있다. 학생 정보의
  값은 LLM에 보내지 않는다. 그래서 같은 공고를 보는 다른 학생의 요청에 같은 결과를 다시 쓴다.
  서버 메모리에만 두고, 서버를 다시 켜면 비워진다.
- 재시도하지 않는다. 시간 예산이 짧다.

로그에는 수, 시간, 토큰 수, 오류의 종류만 남긴다. 학생 정보, 조건 설명, 공고 글은 남기지 않는다.
"""

import logging
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

from src.service.modules.condition_analysis.evidence import (
    PROMPT_VERSION,
    SCHEMA_NAME,
    AnswerError,
    answer_schema,
    build_user_message,
    load_prompt,
    read_answer,
)
from src.service.modules.condition_analysis.retrieval import (
    ChunkSource,
    Passage,
    select_passages,
)
from src.service.modules.condition_analysis.schemas import (
    ConditionAnalysisRequest,
    ConditionInput,
    ConditionResult,
)
from src.service.modules.document_analysis.llm import LlmCallError, LlmClient

logger = logging.getLogger(__name__)

# 요청 하나에 쓰는 시간(초)
REQUEST_BUDGET_SECONDS = 8.0
# 조각을 찾는 임베딩 호출의 제한 시간(초)
SEARCH_TIMEOUT_SECONDS = 2.5
# LLM 호출 한 번의 제한 시간(초). 남은 시간이 더 짧으면 남은 시간을 쓴다.
CALL_TIMEOUT_SECONDS = 6.0
# 남은 시간이 이보다 짧으면 LLM을 부르지 않는다.
MIN_CALL_SECONDS = 0.5
# 동시에 부르는 LLM 호출 수. 서버 전체에서 함께 쓴다.
MAX_CONCURRENT_CALLS = 8
# 캐시에 두는 결과의 최대 수. 넘으면 오래 안 쓴 것부터 버린다.
CACHE_ENTRIES = 5000


class OpinionCache:
    """조건 결과의 메모리 캐시. 여러 스레드가 함께 쓴다."""

    def __init__(self, max_entries: int = CACHE_ENTRIES) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[Hashable, ConditionResult] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> ConditionResult | None:
        with self._lock:
            result = self._entries.get(key)
            if result is not None:
                self._entries.move_to_end(key)
            return result

    def put(self, key: Hashable, result: ConditionResult) -> None:
        with self._lock:
            self._entries[key] = result
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


@dataclass(frozen=True)
class _Outcome:
    """LLM 호출 하나의 결과. 의견을 내지 못했으면 result가 None이고 error에 종류가 있다."""

    result: ConditionResult | None
    error: str | None = None
    called: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


class EvidenceOpinions:
    """ConditionAnalyzer에 넣는 요청 단위 의견 함수. 판정은 하지 않는다."""

    def __init__(
        self,
        source: ChunkSource,
        llm: LlmClient,
        *,
        clock: Callable[[], float] = time.monotonic,
        budget_seconds: float = REQUEST_BUDGET_SECONDS,
        cache: OpinionCache | None = None,
    ) -> None:
        self._source = source
        self._llm = llm
        self._clock = clock
        self._budget_seconds = budget_seconds
        self._cache = cache if cache is not None else OpinionCache()
        self._executor = ThreadPoolExecutor(
            max_workers=MAX_CONCURRENT_CALLS, thread_name_prefix="condition-llm"
        )

    def __call__(self, request: ConditionAnalysisRequest) -> dict[str, ConditionResult]:
        """조건 id → 결과. 의견을 내지 못한 조건은 들어 있지 않다."""
        started = self._clock()
        deadline = started + self._budget_seconds
        # 학생 정보는 항목의 이름만 쓴다. 값은 LLM에 보내지 않고 캐시 열쇠에도 넣지 않는다.
        profile_keys = tuple(sorted(request.student_profile))

        results: dict[str, ConditionResult] = {}
        waiting: list[tuple[ConditionInput, Hashable]] = []
        for condition in request.conditions:
            key = _cache_key(request, condition, profile_keys)
            cached = self._cache.get(key)
            if cached is not None:
                results[condition.condition_id] = cached
            else:
                waiting.append((condition, key))
        cached_count = len(results)

        outcomes: list[_Outcome] = []
        unfinished = 0
        if waiting:
            passages = select_passages(
                self._source,
                request.scholarship_id,
                request.scholarship_version,
                [condition for condition, _ in waiting],
                search_timeout=max(min(SEARCH_TIMEOUT_SECONDS, deadline - self._clock()), 0.1),
            )
            futures: dict[Future[_Outcome], ConditionInput] = {}
            for condition, key in waiting:
                found = passages.get(condition.condition_id) or []
                if not found:
                    outcomes.append(_Outcome(None, "no_passage"))
                    continue
                future = self._executor.submit(
                    self._write, condition, key, profile_keys, found, deadline
                )
                futures[future] = condition
            done, not_done = wait(futures, timeout=max(deadline - self._clock(), 0.0))
            for future in not_done:
                # 아직 시작하지 않은 호출은 취소한다. 이미 부른 호출은 끝나면 캐시에만 넣는다.
                future.cancel()
            unfinished = len(not_done)
            for future in done:
                outcome = future.result()
                outcomes.append(outcome)
                if outcome.result is not None:
                    results[futures[future].condition_id] = outcome.result

        errors = Counter(outcome.error for outcome in outcomes if outcome.error)
        logger.info(
            "조건 의견 scholarshipId=%s version=%s conditions=%d cached=%d llmCalls=%d "
            "answered=%d unfinished=%d errors=%s inputTokens=%d outputTokens=%d seconds=%.3f "
            "model=%s prompt=%s",
            request.scholarship_id,
            request.scholarship_version,
            len(request.conditions),
            cached_count,
            sum(1 for outcome in outcomes if outcome.called),
            len(results) - cached_count,
            unfinished,
            ",".join(f"{code}:{count}" for code, count in sorted(errors.items())) or "-",
            sum(outcome.input_tokens for outcome in outcomes),
            sum(outcome.output_tokens for outcome in outcomes),
            self._clock() - started,
            self._llm.model,
            PROMPT_VERSION,
        )
        return results

    def _write(
        self,
        condition: ConditionInput,
        key: Hashable,
        profile_keys: Sequence[str],
        passages: Sequence[Passage],
        deadline: float,
    ) -> _Outcome:
        """조건 하나의 LLM 호출과 대조. 작업 스레드에서 돈다. 예외를 내지 않는다."""
        remaining = deadline - self._clock()
        if remaining < MIN_CALL_SECONDS:
            return _Outcome(None, "no_time")
        try:
            response = self._llm.complete(
                system=load_prompt(),
                user=build_user_message(condition, profile_keys, passages),
                schema_name=SCHEMA_NAME,
                json_schema=answer_schema(),
                timeout=min(CALL_TIMEOUT_SECONDS, remaining),
            )
        except LlmCallError as exc:
            return _Outcome(None, exc.kind.value, called=True)
        except Exception as exc:  # 오류 메시지에는 요청 내용이 섞일 수 있어 종류만 남긴다
            return _Outcome(None, type(exc).__name__, called=True)
        tokens = {"input_tokens": response.input_tokens, "output_tokens": response.output_tokens}
        try:
            result = read_answer(response.text, condition.condition_id, passages)
        except AnswerError as exc:
            return _Outcome(None, exc.code, called=True, **tokens)
        except Exception as exc:
            return _Outcome(None, type(exc).__name__, called=True, **tokens)
        # 요청의 시간이 지난 뒤에 끝난 호출도 여기서 캐시에 넣는다. 다음 요청이 바로 쓴다.
        self._cache.put(key, result)
        return _Outcome(result, called=True, **tokens)

    def shutdown(self) -> None:
        """대기 중인 호출은 취소하고, 실행 중인 호출은 기다리지 않는다."""
        self._executor.shutdown(wait=False, cancel_futures=True)


def _cache_key(
    request: ConditionAnalysisRequest, condition: ConditionInput, profile_keys: Sequence[str]
) -> Hashable:
    return (
        request.scholarship_id,
        request.scholarship_version,
        condition.condition_id,
        condition.field,
        condition.description,
        condition.source_quote,
        tuple(profile_keys),
    )
