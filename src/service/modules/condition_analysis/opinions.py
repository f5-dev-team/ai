"""요청 하나의 조건들에 대한 의견(이유와 근거)을 만든다.

요청 → 캐시 확인 → 조각 고르기(임베딩 호출 1번) → 조건마다 LLM 호출(동시에 여러 개) → 대조

LLM에는 조건, 요청의 학생 정보(Backend가 고른 항목), 원문 조각을 준다. LLM은 의견(MET·NOT_MET·
NEEDS_REVIEW)과 이유, 근거 구절을 낸다. Backend는 그 의견으로 최종 판정을 바꾸지 않는다.

- 시간: 요청 하나는 REQUEST_BUDGET_SECONDS 안에 끝낸다. Backend는 학생 분석 작업 하나 전체에
  30초를 쓰고, 그 안에서 공고마다 이 API를 차례로 부른다. 한 공고가 오래 걸리면 뒤의 공고가
  의견 없이 넘어간다. 시간 안에 끝나지 않은 조건은 의견 없이 돌려준다(분석기가 "근거 없음"으로
  채운다).
- 캐시: 열쇠는 공고·조건·LLM에 준 학생 정보·날짜다. 같은 학생이 같은 공고를 다시 분석할 때
  쓴다. LLM이 정상으로 답한 결과만 넣는다. 오류, 시간 초과, 쓸 수 없는 출력은 넣지 않는다.
  서버 메모리에만 두고, 서버를 다시 켜면 비워진다.
- 재시도하지 않는다. 시간 예산이 짧다.
- 하루 호출 상한: LLM 호출 수를 서버 메모리에서 세고 한국 시간 자정에 다시 센다. 상한에 닿으면
  남은 조건은 LLM을 부르지 않고 "확인 필요"와 안내 문장으로 채운다. 이 결과는 캐시에 넣지 않는다.
  캐시에 있는 답은 상한과 상관없이 준다.

로그에는 수, 시간, 토큰 수, 오류의 종류만 남긴다. 학생 정보, 조건 설명, 공고 글은 남기지 않는다.
"""

import logging
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

from src.service.modules.condition_analysis.evidence import (
    PROMPT_VERSION,
    SCHEMA_NAME,
    AnswerError,
    answer_schema,
    build_user_message,
    load_prompt,
    read_answer,
)
from src.service.modules.condition_analysis.profile import canonical_profile
from src.service.modules.condition_analysis.retrieval import (
    ChunkSource,
    Passage,
    select_passages,
)
from src.service.modules.condition_analysis.schemas import (
    ConditionAnalysisRequest,
    ConditionInput,
    ConditionResult,
    ConditionStatus,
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
# 하루 호출 상한에 닿은 뒤의 조건에 넣는 이유. 화면에 그대로 보이는 문장이다.
DAILY_LIMIT_REASON = "오늘 AI 의견 생성 한도에 도달했어요. 원문을 직접 확인해 주세요."

_KOREA = timezone(timedelta(hours=9))


def now_in_korea() -> datetime:
    return datetime.now(_KOREA)


def today_in_korea() -> date:
    return now_in_korea().date()


class DailyCallLimit:
    """하루에 부를 수 있는 LLM 호출 수. 여러 스레드가 함께 쓴다.

    서버 메모리에서 세고 한국 시간 자정에 다시 0부터 센다. 서버를 다시 켜도 0부터 센다.
    실패한 호출도 센다(불렀으면 비용이 들 수 있다).
    """

    def __init__(self, limit: int, now: Callable[[], datetime] = now_in_korea) -> None:
        self._limit = max(limit, 0)
        self._now = now
        self._lock = threading.Lock()
        self._day: date | None = None
        self._calls = 0
        self._reported = False

    def take(self) -> bool:
        """호출 하나를 쓴다. 오늘 남은 호출이 없으면 False."""
        with self._lock:
            now = self._turn_the_day()
            if self._calls >= self._limit:
                self._report(now)
                return False
            self._calls += 1
            if self._calls >= self._limit:
                self._report(now)
            return True

    def exhausted(self) -> bool:
        """오늘 남은 호출이 없는지. 호출을 쓰지 않는다."""
        with self._lock:
            now = self._turn_the_day()
            if self._calls < self._limit:
                return False
            self._report(now)
            return True

    @property
    def calls(self) -> int:
        """오늘 쓴 호출 수."""
        with self._lock:
            self._turn_the_day()
            return self._calls

    def _turn_the_day(self) -> datetime:
        now = self._now()
        if now.date() != self._day:
            self._day = now.date()
            self._calls = 0
            self._reported = False
        return now

    def _report(self, now: datetime) -> None:
        """상한에 닿은 것을 하루에 한 번만 남긴다."""
        if self._reported:
            return
        self._reported = True
        logger.warning(
            "조건 의견 하루 LLM 호출 한도 도달 date=%s reachedAt=%s calls=%d limit=%d",
            now.date().isoformat(),
            now.strftime("%H:%M:%S"),
            self._calls,
            self._limit,
        )


def limit_result(condition_id: str) -> ConditionResult:
    """하루 호출 상한에 닿아 LLM을 부르지 않은 조건의 결과."""
    return ConditionResult(
        condition_id=condition_id,
        status=ConditionStatus.NEEDS_REVIEW,
        reason=DAILY_LIMIT_REASON,
        evidence=[],
    )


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
    # 버린 구절의 수(이유별)
    dropped: Counter[str] = field(default_factory=Counter)
    # LLM은 MET·NOT_MET을 냈지만 코드가 확인 필요로 내렸는지
    downgraded: bool = False
    # 하루 호출 상한에 닿아 LLM을 부르지 않았는지
    limited: bool = False


class EvidenceOpinions:
    """ConditionAnalyzer에 넣는 요청 단위 의견 함수."""

    def __init__(
        self,
        source: ChunkSource,
        llm: LlmClient,
        *,
        clock: Callable[[], float] = time.monotonic,
        budget_seconds: float = REQUEST_BUDGET_SECONDS,
        cache: OpinionCache | None = None,
        today: Callable[[], date] = today_in_korea,
        call_limit: DailyCallLimit | None = None,
    ) -> None:
        """call_limit이 없으면 호출 수를 제한하지 않는다."""
        self._source = source
        self._llm = llm
        self._clock = clock
        self._today = today
        self._call_limit = call_limit
        self._budget_seconds = budget_seconds
        self._cache = cache if cache is not None else OpinionCache()
        self._executor = ThreadPoolExecutor(
            max_workers=MAX_CONCURRENT_CALLS, thread_name_prefix="condition-llm"
        )

    def __call__(
        self, request: ConditionAnalysisRequest, spent_seconds: float = 0.0
    ) -> dict[str, ConditionResult]:
        """조건 id → 결과. 의견을 내지 못한 조건은 들어 있지 않다.

        spent_seconds는 이 요청이 여기 오기 전에 이미 쓴 시간이다(색인 확인). 마감은 요청이 시작된
        때부터 센다.
        """
        started = self._clock()
        deadline = started - max(spent_seconds, 0.0) + self._budget_seconds
        profile = request.student_profile
        today = self._today().isoformat()
        # LLM에 주는 학생 정보와 날짜가 캐시 열쇠에 들어간다. 값이 다르면 의견도 다를 수 있다.
        asked = (canonical_profile(profile), today)

        results: dict[str, ConditionResult] = {}
        waiting: list[tuple[ConditionInput, Hashable]] = []
        for condition in request.conditions:
            key = _cache_key(request, condition, asked)
            cached = self._cache.get(key)
            if cached is not None:
                results[condition.condition_id] = cached
            else:
                waiting.append((condition, key))
        cached_count = len(results)

        limited = 0
        if waiting and self._call_limit is not None and self._call_limit.exhausted():
            # 오늘 호출을 다 썼으면 조각도 찾지 않는다(임베딩 호출도 하지 않는다).
            for condition, _ in waiting:
                results[condition.condition_id] = limit_result(condition.condition_id)
            limited = len(waiting)
            waiting = []

        outcomes: list[_Outcome] = []
        unfinished = 0
        if waiting and deadline - self._clock() < MIN_CALL_SECONDS:
            # LLM을 부를 시간이 남지 않았으면 조각도 찾지 않는다(임베딩 호출도 하지 않는다).
            outcomes.extend(_Outcome(None, "no_time") for _ in waiting)
            waiting = []
        if waiting:
            passages = select_passages(
                self._source,
                request.scholarship_id,
                request.scholarship_version,
                [condition for condition, _ in waiting],
                search_timeout=SEARCH_TIMEOUT_SECONDS,
                # 검색(임베딩 전체)에는 요청의 남은 시간까지만 준다. 조각을 꺼낸 뒤에 다시 잰다.
                time_left=lambda: deadline - self._clock(),
            )
            futures: dict[Future[_Outcome], ConditionInput] = {}
            for condition, key in waiting:
                found = passages.get(condition.condition_id) or []
                if not found:
                    outcomes.append(_Outcome(None, "no_passage"))
                    continue
                future = self._executor.submit(
                    self._write, condition, key, profile, today, found, deadline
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
        dropped: Counter[str] = Counter()
        for outcome in outcomes:
            dropped.update(outcome.dropped)
        statuses = Counter(result.status for result in results.values())
        limited += sum(1 for outcome in outcomes if outcome.limited)
        logger.info(
            "조건 의견 scholarshipId=%s version=%s conditions=%d cached=%d llmCalls=%d "
            "answered=%d unfinished=%d limited=%d errors=%s met=%d notMet=%d needsReview=%d "
            "downgraded=%d "
            "droppedQuotes=%s inputTokens=%d outputTokens=%d seconds=%.3f model=%s prompt=%s",
            request.scholarship_id,
            request.scholarship_version,
            len(request.conditions),
            cached_count,
            sum(1 for outcome in outcomes if outcome.called),
            sum(1 for outcome in outcomes if outcome.result is not None and not outcome.limited),
            unfinished,
            limited,
            _counts(errors),
            statuses[ConditionStatus.MET],
            statuses[ConditionStatus.NOT_MET],
            statuses[ConditionStatus.NEEDS_REVIEW],
            sum(1 for outcome in outcomes if outcome.downgraded),
            _counts(dropped),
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
        profile: Mapping[str, Any],
        today: str,
        passages: Sequence[Passage],
        deadline: float,
    ) -> _Outcome:
        """조건 하나의 LLM 호출과 대조. 작업 스레드에서 돈다. 예외를 내지 않는다."""
        remaining = deadline - self._clock()
        if remaining < MIN_CALL_SECONDS:
            return _Outcome(None, "no_time")
        if self._call_limit is not None and not self._call_limit.take():
            # 캐시에 넣지 않는다. 날이 바뀌면 다시 묻는다.
            return _Outcome(limit_result(condition.condition_id), limited=True)
        try:
            response = self._llm.complete(
                system=load_prompt(),
                user=build_user_message(condition, profile, passages, today),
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
            answer = read_answer(response.text, condition, profile, passages)
        except AnswerError as exc:
            return _Outcome(None, exc.code, called=True, **tokens)
        except Exception as exc:
            return _Outcome(None, type(exc).__name__, called=True, **tokens)
        # LLM이 정상으로 답한 결과만 캐시에 넣는다. 요청의 시간이 지난 뒤에 끝난 호출도 여기서
        # 넣어, 같은 요청이 다시 오면 바로 쓴다.
        self._cache.put(key, answer.result)
        return _Outcome(
            answer.result,
            called=True,
            dropped=answer.dropped,
            downgraded=answer.downgraded,
            **tokens,
        )

    def shutdown(self) -> None:
        """대기 중인 호출은 취소하고, 실행 중인 호출은 기다리지 않는다."""
        self._executor.shutdown(wait=False, cancel_futures=True)


def _counts(counter: Counter[str]) -> str:
    """로그에 적는 "종류:수" 목록. 없으면 "-"."""
    return ",".join(f"{code}:{count}" for code, count in sorted(counter.items())) or "-"


def _cache_key(
    request: ConditionAnalysisRequest, condition: ConditionInput, asked: Sequence[str]
) -> Hashable:
    return (
        request.scholarship_id,
        request.scholarship_version,
        condition.condition_id,
        condition.field,
        condition.description,
        condition.source_quote,
        tuple(asked),
    )
