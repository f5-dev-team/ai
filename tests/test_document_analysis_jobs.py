"""작업 저장소의 상태 전이, 100초 마감, 종료 처리를 확인한다.

시간은 FakeClock으로만 넘기고, 워커가 끝나기를 기다릴 때는 완료 신호(jobs.wait)를 쓴다.
"""

import logging
import re

import pytest

from src.service.modules.document_analysis.analyzer import AnalysisOutput, analyze_placeholder
from src.service.modules.document_analysis.jobs import ANALYSIS_DEADLINE_SECONDS, AnalysisJobs
from src.service.modules.document_analysis.schemas import (
    ANALYSIS_ID_PATTERN,
    DocumentAnalysisRequest,
    ProcessingStatus,
    Requirement,
)
from tests.fakes import WAIT_SECONDS, BlockingAnalysis

SECRET_TEXT = "본문-표식-7f3a9c"


def make_request(source_text: str = "공고 본문") -> DocumentAnalysisRequest:
    return DocumentAnalysisRequest(
        scholarship_id="1001", scholarship_version=2, source_text=source_text, documents=[]
    )


def one_requirement() -> Requirement:
    return Requirement(
        field="grade", operator="GTE", expected_value=2, required=True, description="2학년 이상"
    )


def raise_error(request: DocumentAnalysisRequest) -> AnalysisOutput:
    raise RuntimeError(f"분석 실패: {request.source_text}")


@pytest.fixture
def make_jobs(clock):
    created: list[AnalysisJobs] = []

    def _make(analyze) -> AnalysisJobs:
        jobs = AnalysisJobs(analyze=analyze, clock=clock)
        created.append(jobs)
        return jobs

    yield _make
    for jobs in created:
        jobs.shutdown()


def wait_done(jobs: AnalysisJobs, analysis_id: str) -> None:
    assert jobs.wait(analysis_id, WAIT_SECONDS), (
        f"{WAIT_SECONDS}초 안에 끝나지 않음: {jobs.get(analysis_id)}"
    )


def assert_empty_completed(job) -> None:
    assert job.status is ProcessingStatus.COMPLETED
    assert job.requirements_complete is False
    assert job.requirements == []


def test_deadline_is_100_seconds():
    assert ANALYSIS_DEADLINE_SECONDS == 100


def test_placeholder_analysis_completes_with_empty_result(make_jobs):
    jobs = make_jobs(analyze_placeholder)

    analysis_id = jobs.submit(make_request())
    wait_done(jobs, analysis_id)

    job = jobs.get(analysis_id)
    assert re.fullmatch(ANALYSIS_ID_PATTERN, analysis_id)
    assert (job.analysis_id, job.scholarship_id, job.scholarship_version) == (
        analysis_id,
        "1001",
        2,
    )
    assert_empty_completed(job)


def test_analysis_ids_are_unique(make_jobs):
    jobs = make_jobs(analyze_placeholder)

    ids = {jobs.submit(make_request()) for _ in range(20)}

    assert len(ids) == 20


def test_unknown_analysis_id_returns_none(make_jobs):
    assert make_jobs(analyze_placeholder).get("doc-unknown") is None


def test_running_job_has_no_result_yet(make_jobs, blocking_analysis):
    jobs = make_jobs(blocking_analysis)

    analysis_id = jobs.submit(make_request())
    assert blocking_analysis.started.wait(WAIT_SECONDS)

    job = jobs.get(analysis_id)
    assert job.status is ProcessingStatus.RUNNING
    assert job.requirements_complete is None
    assert job.requirements is None


def test_second_job_stays_queued_while_first_is_running(make_jobs, blocking_analysis):
    jobs = make_jobs(blocking_analysis)

    jobs.submit(make_request())
    assert blocking_analysis.started.wait(WAIT_SECONDS)
    second = jobs.submit(make_request())

    job = jobs.get(second)
    assert job.status is ProcessingStatus.QUEUED
    assert job.requirements_complete is None
    assert job.requirements is None


def test_result_of_analysis_is_stored_on_completion(make_jobs):
    output = AnalysisOutput(requirements_complete=True, requirements=[one_requirement()])
    jobs = make_jobs(lambda request: output)

    analysis_id = jobs.submit(make_request())
    wait_done(jobs, analysis_id)

    job = jobs.get(analysis_id)
    assert job.status is ProcessingStatus.COMPLETED
    assert job.requirements_complete is True
    assert job.requirements == [one_requirement()]


def test_exception_in_analysis_marks_job_failed(make_jobs):
    jobs = make_jobs(raise_error)

    analysis_id = jobs.submit(make_request())
    wait_done(jobs, analysis_id)

    job = jobs.get(analysis_id)
    assert job.status is ProcessingStatus.FAILED
    assert job.requirements_complete is None
    assert job.requirements is None


def test_job_just_before_deadline_is_still_running(make_jobs, blocking_analysis, clock):
    jobs = make_jobs(blocking_analysis)
    analysis_id = jobs.submit(make_request())
    assert blocking_analysis.started.wait(WAIT_SECONDS)

    clock.advance(ANALYSIS_DEADLINE_SECONDS - 0.001)

    assert jobs.get(analysis_id).status is ProcessingStatus.RUNNING


def test_running_job_past_deadline_completes_empty_and_ignores_late_result(make_jobs, clock):
    late_output = AnalysisOutput(requirements_complete=True, requirements=[one_requirement()])
    analysis = BlockingAnalysis(output=late_output)
    jobs = make_jobs(analysis)
    try:
        analysis_id = jobs.submit(make_request())
        assert analysis.started.wait(WAIT_SECONDS)

        clock.advance(ANALYSIS_DEADLINE_SECONDS)
        assert_empty_completed(jobs.get(analysis_id))

        # 마감 뒤에 분석이 끝나도 이미 내보낸 결과는 바뀌지 않는다.
        analysis.release.set()
        wait_done(jobs, analysis_id)
        assert_empty_completed(jobs.get(analysis_id))
    finally:
        analysis.release.set()


def test_result_finished_after_deadline_is_discarded_even_without_a_get(make_jobs, clock):
    late_output = AnalysisOutput(requirements_complete=True, requirements=[one_requirement()])
    analysis = BlockingAnalysis(output=late_output)
    jobs = make_jobs(analysis)
    try:
        analysis_id = jobs.submit(make_request())
        assert analysis.started.wait(WAIT_SECONDS)

        # 조회 없이 시간만 지난 뒤 분석이 끝난다. 워커가 스스로 마감을 확인해야 한다.
        clock.advance(ANALYSIS_DEADLINE_SECONDS)
        analysis.release.set()
        wait_done(jobs, analysis_id)

        assert_empty_completed(jobs.get(analysis_id))
    finally:
        analysis.release.set()


def test_exception_after_deadline_is_completed_not_failed(make_jobs, clock):
    def advance_then_fail(request: DocumentAnalysisRequest) -> AnalysisOutput:
        clock.advance(ANALYSIS_DEADLINE_SECONDS)
        raise RuntimeError("늦은 실패")

    jobs = make_jobs(advance_then_fail)

    analysis_id = jobs.submit(make_request())
    wait_done(jobs, analysis_id)

    assert_empty_completed(jobs.get(analysis_id))


def test_queued_job_past_deadline_is_never_started(make_jobs, blocking_analysis, clock):
    jobs = make_jobs(blocking_analysis)
    first = jobs.submit(make_request())
    assert blocking_analysis.started.wait(WAIT_SECONDS)
    second = jobs.submit(make_request())

    clock.advance(ANALYSIS_DEADLINE_SECONDS)
    blocking_analysis.release.set()
    wait_done(jobs, first)
    wait_done(jobs, second)

    assert blocking_analysis.calls == 1
    assert_empty_completed(jobs.get(second))


def test_shutdown_cancels_queued_job_and_does_not_wait_for_running_one(
    make_jobs, blocking_analysis
):
    jobs = make_jobs(blocking_analysis)
    first = jobs.submit(make_request())
    assert blocking_analysis.started.wait(WAIT_SECONDS)
    second = jobs.submit(make_request())

    jobs.shutdown()

    # shutdown이 돌아왔는데 분석은 아직 멈춰 있다. 즉 실행 중인 분석을 기다리지 않았다.
    assert not blocking_analysis.finished.is_set()

    blocking_analysis.release.set()
    wait_done(jobs, first)
    wait_done(jobs, second)
    assert blocking_analysis.calls == 1
    assert jobs.get(second).status is ProcessingStatus.QUEUED


@pytest.mark.parametrize("analyze", [analyze_placeholder, raise_error])
def test_source_text_is_never_logged(make_jobs, caplog, analyze):
    jobs = make_jobs(analyze)

    with caplog.at_level(logging.DEBUG):
        analysis_id = jobs.submit(make_request(source_text=SECRET_TEXT))
        wait_done(jobs, analysis_id)

    assert analysis_id in caplog.text
    assert SECRET_TEXT not in caplog.text
