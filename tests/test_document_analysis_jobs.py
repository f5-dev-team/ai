"""작업 저장소의 상태 전이, 100초 마감, 종료 처리를 확인한다.

시간은 FakeClock으로만 넘기고, 워커가 끝나기를 기다릴 때는 완료 신호(jobs.wait)를 쓴다.
"""

import logging
import re
import threading

import pytest

from src.service.modules.document_analysis import jobs as jobs_module
from src.service.modules.document_analysis.analyzer import AnalysisOutput, analyze_placeholder
from src.service.modules.document_analysis.jobs import (
    ANALYSIS_DEADLINE_SECONDS,
    JOB_RETENTION_SECONDS,
    MAX_REJECTION_LOG_LINES,
    AnalysisJobs,
)
from src.service.modules.document_analysis.schemas import (
    ANALYSIS_ID_PATTERN,
    AnalysisDocument,
    DocumentAnalysisRequest,
    ProcessingStatus,
    Requirement,
    SourceLocation,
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


# ---------- 끝난 작업의 보존 시간 ----------


def test_retention_is_10_minutes():
    assert JOB_RETENTION_SECONDS == 600


@pytest.mark.parametrize(
    ("analyze", "status"),
    [(analyze_placeholder, ProcessingStatus.COMPLETED), (raise_error, ProcessingStatus.FAILED)],
)
def test_finished_job_is_kept_until_retention_then_removed(make_jobs, clock, analyze, status):
    jobs = make_jobs(analyze)
    analysis_id = jobs.submit(make_request())
    wait_done(jobs, analysis_id)

    clock.advance(JOB_RETENTION_SECONDS - 1)
    assert jobs.get(analysis_id).status is status

    clock.advance(1)
    assert jobs.get(analysis_id) is None
    assert len(jobs) == 0


def test_submit_removes_all_jobs_past_retention(make_jobs, clock):
    jobs = make_jobs(analyze_placeholder)
    old_ids = [jobs.submit(make_request()) for _ in range(3)]
    for analysis_id in old_ids:
        wait_done(jobs, analysis_id)
    assert len(jobs) == 3

    clock.advance(JOB_RETENTION_SECONDS)
    new_id = jobs.submit(make_request())
    wait_done(jobs, new_id)

    # 조회하지 않았는데도, 새 작업을 등록할 때 보존 시간이 지난 작업 3개가 지워졌다.
    assert len(jobs) == 1
    assert jobs.get(new_id) is not None
    assert all(jobs.get(analysis_id) is None for analysis_id in old_ids)


def test_submit_keeps_finished_jobs_within_retention(make_jobs, clock):
    jobs = make_jobs(analyze_placeholder)
    old_id = jobs.submit(make_request())
    wait_done(jobs, old_id)

    clock.advance(JOB_RETENTION_SECONDS - 1)
    new_id = jobs.submit(make_request())
    wait_done(jobs, new_id)

    assert len(jobs) == 2
    assert_empty_completed(jobs.get(old_id))


def test_job_in_progress_is_never_removed(make_jobs, blocking_analysis, clock):
    jobs = make_jobs(blocking_analysis)
    running = jobs.submit(make_request())
    assert blocking_analysis.started.wait(WAIT_SECONDS)
    queued = jobs.submit(make_request())

    clock.advance(10_000)
    jobs.submit(make_request())  # 새 작업을 등록하면서 정리가 돈다

    # 실행 중인 작업과 대기 중인 작업이 그대로 남아 있다.
    assert len(jobs) == 3
    # 남아 있으므로 조회된다. 100초 마감은 지났으니 이 조회에서 빈 결과로 끝난다.
    assert_empty_completed(jobs.get(running))
    assert_empty_completed(jobs.get(queued))


def test_job_finished_by_deadline_follows_the_same_retention(make_jobs, blocking_analysis, clock):
    jobs = make_jobs(blocking_analysis)
    analysis_id = jobs.submit(make_request())
    assert blocking_analysis.started.wait(WAIT_SECONDS)

    clock.advance(ANALYSIS_DEADLINE_SECONDS)
    assert_empty_completed(jobs.get(analysis_id))  # 이 조회에서 마감으로 끝났다

    # 보존 시간은 요청 시각이 아니라 끝난 시각부터 센다.
    clock.advance(JOB_RETENTION_SECONDS - 1)
    assert_empty_completed(jobs.get(analysis_id))

    clock.advance(1)
    assert jobs.get(analysis_id) is None


def test_worker_skips_queued_job_that_was_expired_and_removed(make_jobs, blocking_analysis, clock):
    jobs = make_jobs(blocking_analysis)
    first = jobs.submit(make_request())
    assert blocking_analysis.started.wait(WAIT_SECONDS)
    second = jobs.submit(make_request())

    # 둘째 작업이 대기 중에 마감으로 끝나고, 보존 시간이 지나 지워진다.
    clock.advance(ANALYSIS_DEADLINE_SECONDS)
    assert_empty_completed(jobs.get(second))
    clock.advance(JOB_RETENTION_SECONDS)
    assert jobs.get(second) is None

    # 워커가 지워진 둘째 작업을 꺼내도 실행하지 않고 넘어가며, 셋째 작업은 정상 처리한다.
    blocking_analysis.release.set()
    wait_done(jobs, first)
    third = jobs.submit(make_request())
    wait_done(jobs, third)

    assert blocking_analysis.calls == 2
    assert_empty_completed(jobs.get(third))


# ---------- 계약 검증: 규칙을 어긴 조건은 저장하지 않는다 ----------

SECRET_DESCRIPTION = "설명-표식-9ab04d"
SECRET_QUOTE = "인용문-표식-51c2e8"
REJECTION_LOG = "계약 위반 조건 제외"


def request_with_document(document_id: str = "3001") -> DocumentAnalysisRequest:
    return DocumentAnalysisRequest(
        scholarship_id="1001",
        scholarship_version=2,
        source_text=SECRET_TEXT,
        documents=[AnalysisDocument(document_id=document_id, object_key="example.pdf")],
    )


def wrong_operator(description: str = "2학년 초과") -> dict:
    return {
        "field": "grade",
        "operator": "GT",
        "expectedValue": 2,
        "required": True,
        "description": description,
        "sourceQuote": SECRET_QUOTE,
    }


def run_analysis(jobs: AnalysisJobs, request: DocumentAnalysisRequest | None = None):
    analysis_id = jobs.submit(request or make_request())
    wait_done(jobs, analysis_id)
    return analysis_id, jobs.get(analysis_id)


def returning(requirements, complete: object = True):
    """정해진 결과를 돌려주는 가짜 분석 함수."""
    return lambda request: AnalysisOutput(requirements_complete=complete, requirements=requirements)


def test_only_valid_requirements_are_stored_and_complete_becomes_false(make_jobs):
    jobs = make_jobs(returning([one_requirement(), wrong_operator(), None, one_requirement()]))

    _, job = run_analysis(jobs)

    assert job.status is ProcessingStatus.COMPLETED
    assert job.requirements == [one_requirement(), one_requirement()]
    assert job.requirements_complete is False


def test_all_requirements_rejected_still_completes_with_empty_result(make_jobs):
    jobs = make_jobs(returning([wrong_operator(), "조건이 아닌 값"]))

    _, job = run_analysis(jobs)

    assert_empty_completed(job)


@pytest.mark.parametrize("complete", ["yes", 1, None])
def test_complete_that_is_not_a_boolean_is_stored_as_false(make_jobs, complete):
    jobs = make_jobs(returning([one_requirement()], complete=complete))

    _, job = run_analysis(jobs)

    assert job.requirements == [one_requirement()]
    assert job.requirements_complete is False


def test_rejected_requirement_is_logged_with_field_operator_and_reason_only(make_jobs, caplog):
    jobs = make_jobs(returning([one_requirement(), wrong_operator(SECRET_DESCRIPTION)]))

    with caplog.at_level(logging.DEBUG):
        analysis_id, _ = run_analysis(jobs, request_with_document())

    assert (
        f"{REJECTION_LOG} analysisId={analysis_id} index=1 field=grade operator=GT reason=operator"
        in caplog.text
    )
    assert "requirements=1 rejected=1" in caplog.text
    for secret in (SECRET_TEXT, SECRET_DESCRIPTION, SECRET_QUOTE):
        assert secret not in caplog.text


def test_field_that_looks_like_notice_text_is_not_logged(make_jobs, caplog):
    sentence_as_field = {**wrong_operator(), "field": SECRET_DESCRIPTION}
    jobs = make_jobs(returning([sentence_as_field]))

    with caplog.at_level(logging.DEBUG):
        run_analysis(jobs)

    assert REJECTION_LOG in caplog.text
    assert SECRET_DESCRIPTION not in caplog.text


def test_rejection_log_lines_are_capped_per_job(make_jobs, caplog):
    extra = 5
    jobs = make_jobs(returning([wrong_operator()] * (MAX_REJECTION_LOG_LINES + extra)))

    with caplog.at_level(logging.DEBUG):
        _, job = run_analysis(jobs)

    line_logs = [record for record in caplog.records if "index=" in record.getMessage()]
    assert len(line_logs) == MAX_REJECTION_LOG_LINES
    assert f"나머지 {extra}개" in caplog.text
    assert f"rejected={MAX_REJECTION_LOG_LINES + extra}" in caplog.text
    assert_empty_completed(job)


def test_cited_document_must_be_one_of_the_documents_in_the_request(make_jobs):
    cited = Requirement(
        field="grade",
        operator="GTE",
        expected_value=2,
        required=True,
        description="2학년 이상",
        source_location=SourceLocation(document_id="3001", page=1),
    )
    jobs = make_jobs(returning([cited]))

    _, with_document = run_analysis(jobs, request_with_document("3001"))
    _, other_document = run_analysis(jobs, request_with_document("3002"))
    _, without_documents = run_analysis(jobs, make_request())

    assert with_document.requirements == [cited]
    assert with_document.requirements_complete is True
    assert_empty_completed(other_document)
    assert_empty_completed(without_documents)


@pytest.mark.parametrize(
    "requirements",
    [None, "조건", {"field": "grade"}, 3, (item for item in [])],
    ids=["None", "문자열", "dict", "숫자", "제너레이터"],
)
def test_result_whose_requirements_is_not_a_list_marks_job_failed(make_jobs, requirements):
    jobs = make_jobs(returning(requirements))

    _, job = run_analysis(jobs)

    assert job.status is ProcessingStatus.FAILED
    assert job.requirements_complete is None
    assert job.requirements is None


def test_result_that_is_not_an_analysis_output_marks_job_failed(make_jobs):
    jobs = make_jobs(lambda request: None)

    _, job = run_analysis(jobs)

    assert job.status is ProcessingStatus.FAILED


def test_tuple_of_requirements_is_accepted(make_jobs):
    jobs = make_jobs(returning((one_requirement(),)))

    _, job = run_analysis(jobs)

    assert job.requirements == [one_requirement()]
    assert job.requirements_complete is True


def test_get_does_not_wait_while_requirements_are_being_validated(make_jobs, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    real_validate = jobs_module.validate_requirements

    def slow_validate(*args):
        started.set()
        assert release.wait(WAIT_SECONDS), "테스트가 검증을 풀어주지 않았습니다"
        return real_validate(*args)

    monkeypatch.setattr(jobs_module, "validate_requirements", slow_validate)
    jobs = make_jobs(returning([one_requirement()]))
    analysis_id = jobs.submit(make_request())
    try:
        assert started.wait(WAIT_SECONDS)

        # 검증이 멈춰 있는 동안 다른 스레드에서 조회한다. Lock 안에서 검증하면 여기서 막힌다.
        seen = []
        reader = threading.Thread(target=lambda: seen.append(jobs.get(analysis_id)), daemon=True)
        reader.start()
        reader.join(WAIT_SECONDS)

        assert not reader.is_alive(), "검증이 끝날 때까지 조회가 기다렸습니다"
        assert seen[0].status is ProcessingStatus.RUNNING
        assert seen[0].requirements is None
    finally:
        release.set()

    wait_done(jobs, analysis_id)
    assert jobs.get(analysis_id).requirements == [one_requirement()]


def test_result_discarded_at_deadline_is_not_logged_as_rejected(make_jobs, clock, caplog):
    analysis = BlockingAnalysis(
        output=AnalysisOutput(requirements_complete=True, requirements=[wrong_operator()])
    )
    jobs = make_jobs(analysis)
    try:
        with caplog.at_level(logging.DEBUG):
            analysis_id = jobs.submit(make_request())
            assert analysis.started.wait(WAIT_SECONDS)
            clock.advance(ANALYSIS_DEADLINE_SECONDS)
            analysis.release.set()
            wait_done(jobs, analysis_id)

        assert_empty_completed(jobs.get(analysis_id))
        assert REJECTION_LOG not in caplog.text
    finally:
        analysis.release.set()
