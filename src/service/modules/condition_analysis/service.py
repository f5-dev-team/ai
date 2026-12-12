"""비정형 조건 분석의 흐름.

요청 → 색인 확인 → 조건마다 의견(이유와 근거) → 응답

의견을 만드는 방법은 밖에서 넣는다. 서버는 요청 단위 함수(opinions.py의 EvidenceOpinions)를 넣는다.

의견을 내지 못한 조건은 "확인 필요, 근거 없음"으로 채운다. Backend는 요청한 조건마다 결과가 정확히
하나씩 있어야 응답을 받는다. 조건 하나가 실패했다고 응답 전체를 실패시키면 다른 조건의 의견까지
버려진다.

색인이 없으면 IndexNotFoundError(404), 어느 조건의 의견도 내지 못했으면
AnalysisUnavailableError(503)다. Backend는 200이 아니면 그 공고의 조건을 의견 없이 확인 필요로 둔다.

로그에는 수와 시간만 남긴다. 학생 정보, 조건 설명, 인용문은 남기지 않는다.
"""

import logging
import time
from collections.abc import Callable, Mapping
from typing import Protocol

from src.service.modules.condition_analysis.schemas import (
    ConditionAnalysisRequest,
    ConditionAnalysisResponse,
    ConditionInput,
    ConditionResult,
    ConditionStatus,
)

logger = logging.getLogger(__name__)

# 근거를 찾지 못했거나 의견을 내지 못한 조건의 이유. 화면에 그대로 보이는 문장이다.
# Backend는 빈 reason을 받지 않는다.
NO_EVIDENCE_REASON = "판단에 필요한 근거를 원문에서 찾지 못했어요."


class IndexNotFoundError(Exception):
    """요청한 공고·버전의 색인이 없다. 재분석 전의 공고이거나 다른 버전이다."""


class AnalysisUnavailableError(Exception):
    """어느 조건의 의견도 내지 못했다(LLM 장애, 시간 초과)."""


class ChunkIndex(Protocol):
    def has(self, scholarship_id: str, scholarship_version: int) -> bool:
        """그 공고·버전의 원문이 색인돼 있는지."""
        ...


class NoIndex:
    """색인이 하나도 없는 상태. 색인 저장소를 연결하기 전의 기본값이다."""

    def has(self, scholarship_id: str, scholarship_version: int) -> bool:
        return False


# 조건 하나의 의견. 내지 못하면 None을 돌려주거나 예외를 낸다.
OpinionFn = Callable[[ConditionAnalysisRequest, ConditionInput], ConditionResult | None]
# 요청 하나의 의견 전부(조건 id → 결과). 의견을 내지 못한 조건은 넣지 않는다.
# 조건들을 한꺼번에 다뤄야 할 때 쓴다(검색 한 번, LLM 호출 여러 개를 동시에).
# 두 번째 값은 이 요청이 이미 쓴 시간(초)이다. 의견 쪽은 자기 시간 예산에서 이만큼을 뺀다.
OpinionsFn = Callable[[ConditionAnalysisRequest, float], Mapping[str, ConditionResult | None]]

ConditionAnalyzeFn = Callable[[ConditionAnalysisRequest], ConditionAnalysisResponse]


def no_opinion(request: ConditionAnalysisRequest, condition: ConditionInput) -> None:
    """의견을 내지 않는다. 판정 단계를 연결하기 전의 기본값이다."""
    return None


def fallback_result(condition_id: str) -> ConditionResult:
    return ConditionResult(
        condition_id=condition_id,
        status=ConditionStatus.NEEDS_REVIEW,
        reason=NO_EVIDENCE_REASON,
        evidence=[],
    )


class ConditionAnalyzer:
    def __init__(
        self,
        index: ChunkIndex | None = None,
        opinion: OpinionFn = no_opinion,
        clock: Callable[[], float] = time.monotonic,
        opinions: OpinionsFn | None = None,
    ) -> None:
        """opinions를 주면 요청 단위로 의견을 받고, 없으면 opinion을 조건마다 부른다."""
        self._index = index or NoIndex()
        self._opinion = opinion
        self._opinions = opinions
        self._clock = clock

    def __call__(self, request: ConditionAnalysisRequest) -> ConditionAnalysisResponse:
        # 요청의 시간 예산은 여기서부터 센다. 색인을 확인하느라 기다린 시간도 예산에 들어간다.
        started = self._clock()
        scholarship_id, version = request.scholarship_id, request.scholarship_version
        if not self._index.has(scholarship_id, version):
            logger.info(
                "조건 분석 색인 없음 scholarshipId=%s version=%s conditions=%d",
                scholarship_id,
                version,
                len(request.conditions),
            )
            raise IndexNotFoundError(f"색인이 없습니다 scholarshipId={scholarship_id}")

        answers = self._answers(request, started)
        results: list[ConditionResult] = []
        failed = 0
        for condition in request.conditions:
            result = answers.get(condition.condition_id)
            if result is None:
                failed += 1
                result = fallback_result(condition.condition_id)
            results.append(result)

        with_evidence = sum(1 for result in results if result.evidence)
        logger.info(
            "조건 분석 완료 scholarshipId=%s version=%s conditions=%d withEvidence=%d "
            "noEvidence=%d failed=%d seconds=%.3f",
            scholarship_id,
            version,
            len(results),
            with_evidence,
            len(results) - with_evidence,
            failed,
            self._clock() - started,
        )
        if results and failed == len(results):
            # 전부 실패했으면 빈 의견만 든 200 대신 실패를 알린다. Backend는 의견 없이 넘어간다.
            raise AnalysisUnavailableError("의견을 낸 조건이 없습니다")
        return ConditionAnalysisResponse(
            scholarship_id=scholarship_id, scholarship_version=version, results=results
        )

    def _answers(
        self, request: ConditionAnalysisRequest, started: float
    ) -> dict[str, ConditionResult | None]:
        """조건 id → 결과. 의견을 내지 못한 조건은 None이거나 들어 있지 않다.

        started는 요청을 받기 시작한 시각이다.
        """
        if self._opinions is None:
            return {
                condition.condition_id: self._checked(
                    request, condition, lambda c=condition: self._opinion(request, c)
                )
                for condition in request.conditions
            }
        try:
            given = self._opinions(request, self._clock() - started)
        except Exception as exc:
            self._log_failure(request, exc)
            return {}
        return {
            condition.condition_id: self._checked(
                request, condition, lambda c=condition: given.get(c.condition_id)
            )
            for condition in request.conditions
        }

    def _log_failure(self, request: ConditionAnalysisRequest, exc: Exception) -> None:
        # 오류 메시지에는 공고 본문이나 학생 정보가 섞일 수 있어 종류만 남긴다.
        logger.warning(
            "조건 의견 실패 scholarshipId=%s version=%s errorType=%s",
            request.scholarship_id,
            request.scholarship_version,
            type(exc).__name__,
        )

    def _checked(
        self,
        request: ConditionAnalysisRequest,
        condition: ConditionInput,
        get: Callable[[], ConditionResult | None],
    ) -> ConditionResult | None:
        """조건 하나의 결과. 의견을 내지 못했으면 None."""
        try:
            result = get()
        except Exception as exc:  # 조건 하나의 오류로 다른 조건의 의견을 버리지 않는다
            self._log_failure(request, exc)
            return None
        if result is None:
            return None
        if result.condition_id != condition.condition_id:
            # 다른 조건의 결과가 섞이면 Backend가 응답 전체를 버린다.
            logger.warning(
                "조건 의견의 conditionId가 요청과 다름 scholarshipId=%s version=%s",
                request.scholarship_id,
                request.scholarship_version,
            )
            return None
        return result
