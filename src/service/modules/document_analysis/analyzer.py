"""문서 분석 함수의 형태.

분석 함수는 요청을 받아 조건 목록을 돌려주는 동기 함수다.
서버는 SourceAnalyzer를 쓴다. 요청을 출처별 텍스트(AnalysisInput)로 바꾼 뒤 조건 추출 함수에 넘긴다.
조건 추출은 아직 없어서 extract_nothing이 "추출 미완료, 조건 0개"를 돌려준다.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from src.service.modules.document.repository import DocumentRepository
from src.service.modules.document_analysis.schemas import DocumentAnalysisRequest, Requirement
from src.service.modules.document_analysis.sources import AnalysisInput, SourceLoader


@dataclass(frozen=True)
class AnalysisOutput:
    requirements_complete: bool
    requirements: list[Requirement] = field(default_factory=list)


AnalyzeFn = Callable[[DocumentAnalysisRequest], AnalysisOutput]
ExtractFn = Callable[[AnalysisInput], AnalysisOutput]


class NoUsableSourceError(Exception):
    """본문이 없고 첨부도 하나도 읽지 못했다. 작업은 FAILED로 끝난다."""


def analyze_placeholder(request: DocumentAnalysisRequest) -> AnalysisOutput:
    """조건을 추출하지 않고 바로 "추출 미완료, 조건 0개"를 돌려준다."""
    return AnalysisOutput(requirements_complete=False, requirements=[])


def extract_nothing(analysis_input: AnalysisInput) -> AnalysisOutput:
    """조건 추출 자리. 출처는 받지만 조건을 만들지 않는다."""
    return AnalysisOutput(requirements_complete=False, requirements=[])


class SourceAnalyzer:
    """요청 → 출처별 텍스트 → 조건 추출. 계약 검증과 100초 마감은 jobs.py가 맡는다."""

    def __init__(self, loader: SourceLoader, extract: ExtractFn = extract_nothing) -> None:
        self._loader = loader
        self._extract = extract

    def __call__(self, request: DocumentAnalysisRequest) -> AnalysisOutput:
        analysis_input = self._loader.load(request)
        if not analysis_input.sources:
            # 읽은 것이 없는데 COMPLETED(빈 결과)를 주면 Backend가 그 공고를 READY로 만든다.
            # FAILED로 끝내 Backend가 CONDITION_EXTRACTION_FAILED로 처리하게 한다.
            raise NoUsableSourceError(
                f"읽을 수 있는 출처가 없습니다 skipped={len(analysis_input.skipped)}"
            )
        output = self._extract(analysis_input)
        if analysis_input.skipped and output.requirements_complete:
            # 읽지 못한 첨부가 있으면 조건이 빠졌을 수 있다.
            return replace(output, requirements_complete=False)
        return output


def build_default_analyzer() -> SourceAnalyzer:
    """서버용 분석기. S3 저장소는 첫 첨부를 받을 때 만든다."""
    return SourceAnalyzer(SourceLoader(store_factory=DocumentRepository))
