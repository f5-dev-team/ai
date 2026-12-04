"""문서 분석 함수의 형태.

분석 함수는 요청을 받아 조건 목록을 돌려주는 동기 함수다.
지금은 조건을 추출하지 않는 자리 표시 함수만 있다.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from src.service.modules.document_analysis.schemas import DocumentAnalysisRequest, Requirement


@dataclass(frozen=True)
class AnalysisOutput:
    requirements_complete: bool
    requirements: list[Requirement] = field(default_factory=list)


AnalyzeFn = Callable[[DocumentAnalysisRequest], AnalysisOutput]


def analyze_placeholder(request: DocumentAnalysisRequest) -> AnalysisOutput:
    """조건을 추출하지 않고 바로 "추출 미완료, 조건 0개"를 돌려준다."""
    return AnalysisOutput(requirements_complete=False, requirements=[])
