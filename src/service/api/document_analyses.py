"""문서 분석 API.

POST는 작업만 등록하고 바로 202를 돌려준다. 분석은 백그라운드에서 실행된다.
GET은 상태와 결과를 돌려준다.
"""

from fastapi import APIRouter, HTTPException, Request, status

from src.service.modules.document_analysis.jobs import AnalysisJobs
from src.service.modules.document_analysis.schemas import (
    DocumentAnalysisAccepted,
    DocumentAnalysisRequest,
    DocumentAnalysisResult,
    ProcessingStatus,
)

# 경로 끝에 "/"를 붙이지 않는다. 붙이면 Backend 요청에 307(리다이렉트)이 나가고,
# Backend는 리다이렉트를 따라가지 않는다.
router = APIRouter(
    prefix="/api/ai/document-analyses",
    tags=["Document Analyses"],
)


def _jobs(request: Request) -> AnalysisJobs:
    return request.app.state.analysis_jobs


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=DocumentAnalysisAccepted,
)
def create_document_analysis(
    body: DocumentAnalysisRequest, request: Request
) -> DocumentAnalysisAccepted:
    analysis_id = _jobs(request).submit(body)
    # 등록 직후의 상태를 다시 읽지 않는다. 분석이 바로 실패해도 POST 응답에 FAILED가 실리면
    # Backend가 응답 전체를 버리기 때문이다.
    return DocumentAnalysisAccepted(
        analysis_id=analysis_id,
        processing_status=ProcessingStatus.QUEUED,
    )


@router.get("/{analysis_id}", response_model=DocumentAnalysisResult)
def get_document_analysis(analysis_id: str, request: Request) -> DocumentAnalysisResult:
    job = _jobs(request).get(analysis_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="analysis not found")
    return DocumentAnalysisResult(
        analysis_id=job.analysis_id,
        scholarship_id=job.scholarship_id,
        scholarship_version=job.scholarship_version,
        processing_status=job.status,
        requirements_complete=job.requirements_complete,
        requirements=job.requirements,
        application_start_at=job.application_start_at,
        application_end_at=job.application_end_at,
        application_period_text=job.application_period_text,
    )
