"""문서 분석 작업 저장소와 백그라운드 실행.

작업은 이 프로세스의 메모리에만 있다. 그래서 uvicorn 워커는 1개여야 하고,
서버를 재시작하면 진행 중이던 작업은 사라진다.

상태: QUEUED -> RUNNING -> COMPLETED 또는 FAILED
요청 시각부터 ANALYSIS_DEADLINE_SECONDS가 지나면 결과를 기다리지 않고
COMPLETED(requirementsComplete=false, requirements=[])로 끝낸다.
"""

import logging
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass

from src.service.modules.document_analysis.analyzer import AnalyzeFn
from src.service.modules.document_analysis.schemas import (
    DocumentAnalysisRequest,
    ProcessingStatus,
    Requirement,
)

logger = logging.getLogger(__name__)

# Backend는 요청부터 2분 안에 완료를 받지 못하면 그 공고를 실패 처리한다. 여유를 두고 먼저 끊는다.
ANALYSIS_DEADLINE_SECONDS = 100

_IN_PROGRESS = (ProcessingStatus.QUEUED, ProcessingStatus.RUNNING)


@dataclass(frozen=True)
class JobSnapshot:
    """조회 시점의 작업 상태 사본."""

    analysis_id: str
    scholarship_id: str
    scholarship_version: int
    status: ProcessingStatus
    requirements_complete: bool | None
    requirements: list[Requirement] | None


@dataclass
class _Job:
    # 공고 본문(sourceText)은 여기에 저장하지 않는다.
    analysis_id: str
    scholarship_id: str
    scholarship_version: int
    created_at: float
    future: Future
    status: ProcessingStatus = ProcessingStatus.QUEUED
    requirements_complete: bool | None = None
    requirements: list[Requirement] | None = None


class AnalysisJobs:
    def __init__(self, analyze: AnalyzeFn, clock: Callable[[], float] = time.monotonic) -> None:
        self._analyze = analyze
        self._clock = clock
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        # 분석은 한 번에 하나씩 실행한다.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="document-analysis")

    def submit(self, request: DocumentAnalysisRequest) -> str:
        """작업을 등록하고 analysisId를 돌려준다. 분석이 끝나기를 기다리지 않는다."""
        analysis_id = f"doc-{uuid.uuid4().hex}"
        with self._lock:
            future = self._executor.submit(self._run, analysis_id, request)
            self._jobs[analysis_id] = _Job(
                analysis_id=analysis_id,
                scholarship_id=request.scholarship_id,
                scholarship_version=request.scholarship_version,
                created_at=self._clock(),
                future=future,
            )
        logger.info(
            "문서 분석 등록 analysisId=%s scholarshipId=%s version=%s status=QUEUED documents=%d",
            analysis_id,
            request.scholarship_id,
            request.scholarship_version,
            len(request.documents),
        )
        return analysis_id

    def get(self, analysis_id: str) -> JobSnapshot | None:
        """작업 상태를 돌려준다. 모르는 id면 None."""
        with self._lock:
            job = self._jobs.get(analysis_id)
            if job is None:
                return None
            self._expire_if_overdue(job, checked_at="조회")
            return JobSnapshot(
                analysis_id=job.analysis_id,
                scholarship_id=job.scholarship_id,
                scholarship_version=job.scholarship_version,
                status=job.status,
                requirements_complete=job.requirements_complete,
                requirements=None if job.requirements is None else list(job.requirements),
            )

    def wait(self, analysis_id: str, timeout: float) -> bool:
        """작업을 맡은 워커가 끝날 때까지 기다린다. 제한 시간 안에 끝나면 True.

        취소된 작업(서버 종료 등)도 끝난 것으로 본다.
        """
        with self._lock:
            future = self._jobs[analysis_id].future
        # concurrent.futures.wait()는 shutdown으로 취소된 작업을 끝난 것으로 알려 주지 않는다.
        # Future.exception()은 완료와 취소를 모두 알려 준다.
        try:
            future.exception(timeout=timeout)
        except CancelledError:
            return True
        except TimeoutError:
            return False
        return True

    def shutdown(self) -> None:
        """대기 중인 작업은 취소하고, 실행 중인 분석은 기다리지 않는다."""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run(self, analysis_id: str, request: DocumentAnalysisRequest) -> None:
        with self._lock:
            job = self._jobs[analysis_id]
            self._expire_if_overdue(job, checked_at="실행 직전")
            if job.status is not ProcessingStatus.QUEUED:
                return
            job.status = ProcessingStatus.RUNNING
            waited = self._clock() - job.created_at
        logger.info(
            "문서 분석 시작 analysisId=%s status=RUNNING waitedSeconds=%.3f", analysis_id, waited
        )

        complete: bool | None = None
        requirements: list[Requirement] | None = None
        error: BaseException | None = None
        try:
            output = self._analyze(request)
            complete = bool(output.requirements_complete)
            requirements = list(output.requirements)
        except Exception as exc:  # 분석 중 어떤 오류든 이 작업 하나만 FAILED로 끝낸다
            error = exc

        with self._lock:
            elapsed = self._clock() - job.created_at
            if job.status is not ProcessingStatus.RUNNING:
                logger.info(
                    "늦게 끝난 분석 결과를 버림 analysisId=%s status=%s elapsedSeconds=%.3f",
                    analysis_id,
                    job.status.value,
                    elapsed,
                )
                return
            if elapsed >= ANALYSIS_DEADLINE_SECONDS:
                self._complete_empty(job, elapsed, checked_at="분석 종료")
                return
            if error is not None:
                job.status = ProcessingStatus.FAILED
            else:
                job.status = ProcessingStatus.COMPLETED
                job.requirements_complete = complete
                job.requirements = requirements

        if error is not None:
            # 오류 메시지에는 공고 본문이 섞일 수 있어 종류와 발생 위치만 남긴다.
            logger.error(
                "문서 분석 실패 analysisId=%s status=FAILED errorType=%s elapsedSeconds=%.3f\n%s",
                analysis_id,
                type(error).__name__,
                elapsed,
                "".join(traceback.format_tb(error.__traceback__)),
            )
        else:
            logger.info(
                "문서 분석 완료 analysisId=%s status=COMPLETED requirementsComplete=%s "
                "requirements=%d elapsedSeconds=%.3f",
                analysis_id,
                complete,
                len(requirements or []),
                elapsed,
            )

    def _expire_if_overdue(self, job: _Job, checked_at: str) -> None:
        """마감이 지난 진행 중 작업을 빈 결과로 끝낸다. Lock을 잡은 상태에서 부른다."""
        if job.status not in _IN_PROGRESS:
            return
        elapsed = self._clock() - job.created_at
        if elapsed >= ANALYSIS_DEADLINE_SECONDS:
            self._complete_empty(job, elapsed, checked_at)

    def _complete_empty(self, job: _Job, elapsed: float, checked_at: str) -> None:
        previous = job.status
        job.status = ProcessingStatus.COMPLETED
        job.requirements_complete = False
        job.requirements = []
        logger.warning(
            "문서 분석 마감 초과 analysisId=%s %s->COMPLETED requirementsComplete=False "
            "requirements=0 elapsedSeconds=%.3f checkedAt=%s",
            job.analysis_id,
            previous.value,
            elapsed,
            checked_at,
        )
