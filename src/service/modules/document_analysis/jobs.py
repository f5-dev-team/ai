"""문서 분석 작업 저장소와 백그라운드 실행.

작업은 이 프로세스의 메모리에만 있다. 그래서 uvicorn 워커는 1개여야 하고,
서버를 재시작하면 진행 중이던 작업은 사라진다.

상태: QUEUED -> RUNNING -> COMPLETED 또는 FAILED
요청 시각부터 ANALYSIS_DEADLINE_SECONDS가 지나면 결과를 기다리지 않고
COMPLETED(requirementsComplete=false, requirements=[])로 끝낸다.

분석이 끝나면 저장하기 전에 조건을 Backend 계약 규칙으로 검사한다(contract_validator).
규칙을 어긴 조건은 빼고 requirementsComplete를 false로 낮춘다.
신청 기간도 같은 때에 검사한다. 어긴 값만 null로 비우고 requirementsComplete는 바꾸지 않는다.
신청 기간은 COMPLETED로 끝난 작업에만 저장한다. 마감 초과(빈 결과), FAILED, 진행 중은 null이다.

끝난 작업(COMPLETED, FAILED)은 끝난 시각부터 JOB_RETENTION_SECONDS 동안만 보관한다.
정리는 새 작업을 등록할 때 한다. 진행 중인 작업은 지우지 않는다.
"""

import logging
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date

from src.service.modules.document_analysis.analyzer import AnalyzeFn
from src.service.modules.document_analysis.contract_validator import (
    PeriodValidation,
    RejectedRequirement,
    validate_application_period,
    validate_requirements,
)
from src.service.modules.document_analysis.schemas import (
    DocumentAnalysisRequest,
    ProcessingStatus,
    Requirement,
)

logger = logging.getLogger(__name__)

# Backend는 요청부터 2분 안에 완료를 받지 못하면 그 공고를 실패 처리한다. 여유를 두고 먼저 끊는다.
ANALYSIS_DEADLINE_SECONDS = 100

# 끝난 작업을 보관하는 시간. Backend는 요청 후 2분 안에 결과를 읽으므로 넉넉하게 둔다.
# 너무 일찍 지우면 조회가 404가 되어 Backend가 그 공고를 실패 처리한다.
JOB_RETENTION_SECONDS = 600

# 한 작업에서 뺀 조건을 한 줄씩 로그로 남기는 최대 개수. 넘으면 남은 개수만 남긴다.
MAX_REJECTION_LOG_LINES = 20

_IN_PROGRESS = (ProcessingStatus.QUEUED, ProcessingStatus.RUNNING)

_NO_PERIOD = PeriodValidation(start=None, end=None, text=None, cleared=())


def _period_values(output: object) -> tuple[object, object, object]:
    """분석 결과의 신청 기간을 계약 검증기에 넘길 세 값(시작, 마감, 원문)으로 바꾼다.

    날짜(date)만 "YYYY-MM-DD" 문자열로 바꾼다. 그 밖의 타입은 그대로 넘겨 검증기가 비우게 한다.
    신청 기간이 잘못된 모양이어도 예외를 던지지 않는다. 조건 결과까지 버리지 않기 위해서다.
    """
    period = getattr(output, "application_period", None)
    if period is None:
        return None, None, None
    return (
        _iso_date(getattr(period, "start", None)),
        _iso_date(getattr(period, "end", None)),
        getattr(period, "text", None),
    )


def _iso_date(value: object) -> object:
    # datetime은 date의 하위 클래스지만 시각이 붙어 나가므로 바꾸지 않는다(검증기가 비운다).
    return value.isoformat() if type(value) is date else value


def _period_kind(period: PeriodValidation) -> str:
    """로그용. 날짜가 있으면 dates, 원문만 있으면 text, 아무것도 없으면 none."""
    if period.start is not None or period.end is not None:
        return "dates"
    return "text" if period.text is not None else "none"


@dataclass(frozen=True)
class JobSnapshot:
    """조회 시점의 작업 상태 사본."""

    analysis_id: str
    scholarship_id: str
    scholarship_version: int
    status: ProcessingStatus
    requirements_complete: bool | None
    requirements: list[Requirement] | None
    # 신청 기간. 날짜는 "YYYY-MM-DD". 모르거나 COMPLETED가 아니면 None
    application_start_at: str | None = None
    application_end_at: str | None = None
    application_period_text: str | None = None


@dataclass
class _Job:
    # 공고 본문(sourceText)은 여기에 저장하지 않는다.
    analysis_id: str
    scholarship_id: str
    scholarship_version: int
    created_at: float
    status: ProcessingStatus = ProcessingStatus.QUEUED
    requirements_complete: bool | None = None
    requirements: list[Requirement] | None = None
    # 계약 검사를 통과한 신청 기간. 분석이 COMPLETED로 끝났을 때만 채운다.
    application_start_at: str | None = None
    application_end_at: str | None = None
    application_period_text: str | None = None
    # COMPLETED나 FAILED가 된 시각. 진행 중이면 None이고, None인 작업은 지우지 않는다.
    finished_at: float | None = None
    # 등록 직후 submit()이 채운다.
    future: Future = field(init=False, repr=False)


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
            removed = self._remove_expired()
            job = _Job(
                analysis_id=analysis_id,
                scholarship_id=request.scholarship_id,
                scholarship_version=request.scholarship_version,
                created_at=self._clock(),
            )
            # 워커는 Lock을 잡아야 일을 시작하므로, future를 채우기 전에 job을 쓰는 일은 없다.
            job.future = self._executor.submit(self._run, job, request)
            self._jobs[analysis_id] = job
        if removed:
            logger.info("보존 시간이 지난 작업 삭제 count=%d checkedAt=등록", removed)
        logger.info(
            "문서 분석 등록 analysisId=%s scholarshipId=%s version=%s status=QUEUED documents=%d",
            analysis_id,
            request.scholarship_id,
            request.scholarship_version,
            len(request.documents),
        )
        return analysis_id

    def get(self, analysis_id: str) -> JobSnapshot | None:
        """작업 상태를 돌려준다. 모르는 id이거나 보존 시간이 지난 작업이면 None."""
        with self._lock:
            job = self._jobs.get(analysis_id)
            if job is None:
                return None
            self._expire_if_overdue(job, checked_at="조회")
            # 조회한 작업 하나만 확인한다. 전체 정리는 submit()에서 한다.
            if self._is_retention_over(job):
                del self._jobs[analysis_id]
                logger.info("보존 시간이 지난 작업 삭제 analysisId=%s checkedAt=조회", analysis_id)
                return None
            return JobSnapshot(
                analysis_id=job.analysis_id,
                scholarship_id=job.scholarship_id,
                scholarship_version=job.scholarship_version,
                status=job.status,
                requirements_complete=job.requirements_complete,
                requirements=None if job.requirements is None else list(job.requirements),
                application_start_at=job.application_start_at,
                application_end_at=job.application_end_at,
                application_period_text=job.application_period_text,
            )

    def wait(self, analysis_id: str, timeout: float) -> bool:
        """작업을 맡은 워커가 끝날 때까지 기다린다. 제한 시간 안에 끝나면 True.

        취소된 작업(서버 종료 등)도 끝난 것으로 본다. 이미 지워진 작업이면 KeyError.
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

    def __len__(self) -> int:
        """저장하고 있는 작업 수."""
        with self._lock:
            return len(self._jobs)

    def _run(self, job: _Job, request: DocumentAnalysisRequest) -> None:
        # 저장소를 다시 찾지 않고 job을 직접 받는다. 대기 중에 마감으로 끝난 작업은
        # 워커가 꺼내기 전에 저장소에서 지워졌을 수 있다.
        analysis_id = job.analysis_id
        with self._lock:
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
        rejected: list[RejectedRequirement] = []
        period = _NO_PERIOD
        error: BaseException | None = None
        try:
            output = self._analyze(request)
            raw_requirements = output.requirements
            if not isinstance(raw_requirements, list | tuple):
                # 조건 하나가 아니라 결과 묶음이 틀렸다. 분석 함수의 오류로 보고 FAILED로 끝낸다.
                raise TypeError("분석 결과의 requirements가 목록이 아닙니다")
            # 조건을 저장하기 전에 Backend 계약 규칙으로 검사한다. 어긴 조건만 빠진다.
            # Lock을 잡기 전에 한다. 검사하는 동안 조회(GET)가 기다리지 않게 하기 위해서다.
            checked = validate_requirements(
                raw_requirements,
                output.requirements_complete,
                {document.document_id for document in request.documents},
            )
            complete = checked.requirements_complete
            requirements = checked.requirements
            rejected = checked.rejected
            # 신청 기간은 어긴 값만 비운다. 조건과 달리 requirementsComplete에 반영하지 않는다.
            period = validate_application_period(*_period_values(output))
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
                job.application_start_at = period.start
                job.application_end_at = period.end
                job.application_period_text = period.text
            job.finished_at = self._clock()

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
            self._log_rejected(analysis_id, rejected)
            if period.cleared:
                # 무엇을 비웠는지 이유 이름만 남긴다. 원문은 공고 본문이라 남기지 않는다.
                logger.warning(
                    "계약 위반 신청 기간 값 비움 analysisId=%s reasons=%s",
                    analysis_id,
                    ",".join(period.cleared),
                )
            logger.info(
                "문서 분석 완료 analysisId=%s status=COMPLETED requirementsComplete=%s "
                "requirements=%d rejected=%d elapsedSeconds=%.3f period=%s",
                analysis_id,
                complete,
                len(requirements or []),
                len(rejected),
                elapsed,
                _period_kind(period),
            )

    @staticmethod
    def _log_rejected(analysis_id: str, rejected: list[RejectedRequirement]) -> None:
        # 뺀 조건은 field, operator, 이유만 남긴다. 인용문과 설명은 공고 본문이라 남기지 않는다.
        for item in rejected[:MAX_REJECTION_LOG_LINES]:
            logger.warning(
                "계약 위반 조건 제외 analysisId=%s index=%d field=%s operator=%s reason=%s",
                analysis_id,
                item.index,
                item.field,
                item.operator,
                item.reason,
            )
        omitted = len(rejected) - MAX_REJECTION_LOG_LINES
        if omitted > 0:
            logger.warning(
                "계약 위반 조건 제외 analysisId=%s 나머지 %d개는 줄 단위 로그 생략",
                analysis_id,
                omitted,
            )

    def _is_retention_over(self, job: _Job) -> bool:
        """끝난 지 보존 시간이 지났는지. 진행 중인 작업은 항상 False."""
        if job.finished_at is None:
            return False
        return self._clock() - job.finished_at >= JOB_RETENTION_SECONDS

    def _remove_expired(self) -> int:
        """보존 시간이 지난 끝난 작업을 지우고 개수를 돌려준다. Lock을 잡은 상태에서 부른다."""
        expired = [
            analysis_id for analysis_id, job in self._jobs.items() if self._is_retention_over(job)
        ]
        for analysis_id in expired:
            del self._jobs[analysis_id]
        return len(expired)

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
        job.finished_at = self._clock()
        logger.warning(
            "문서 분석 마감 초과 analysisId=%s %s->COMPLETED requirementsComplete=False "
            "requirements=0 elapsedSeconds=%.3f checkedAt=%s",
            job.analysis_id,
            previous.value,
            elapsed,
            checked_at,
        )
