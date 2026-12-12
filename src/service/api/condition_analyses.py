"""비정형 조건 분석 API.

Backend가 학생 분석 중에 확인 필요로 남은 TEXT 조건을 보내면, 조건마다 이유와 공고 원문 근거를
돌려준다. 동기 요청이고 200만 성공이다. Backend는 200이 아니면 그 공고의 조건을 의견 없이 둔다.
"""

import logging

from fastapi import APIRouter, HTTPException, Request, status

from src.service.modules.condition_analysis.schemas import (
    ConditionAnalysisRequest,
    ConditionAnalysisResponse,
)
from src.service.modules.condition_analysis.service import (
    AnalysisUnavailableError,
    ConditionAnalyzeFn,
    IndexNotFoundError,
)

logger = logging.getLogger(__name__)

# 경로 끝에 "/"를 붙이지 않는다(document_analyses.py와 같은 이유).
router = APIRouter(
    prefix="/api/ai/condition-analyses",
    tags=["Condition Analyses"],
)


def _analyzer(request: Request) -> ConditionAnalyzeFn:
    return request.app.state.condition_analyzer


# async가 아닌 함수라 FastAPI가 별도 스레드에서 실행한다. 오래 걸려도 다른 요청을 막지 않는다.
@router.post("", response_model=ConditionAnalysisResponse)
def create_condition_analysis(
    body: ConditionAnalysisRequest, request: Request
) -> ConditionAnalysisResponse:
    try:
        return _analyzer(request)(body)
    except IndexNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="index not found"
        ) from None
    except AnalysisUnavailableError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="analysis unavailable"
        ) from None
    except Exception as exc:
        # 오류 메시지에는 공고 본문이나 학생 정보가 섞일 수 있어 종류만 남긴다.
        logger.error("조건 분석 실패 errorType=%s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="analysis unavailable"
        ) from None
