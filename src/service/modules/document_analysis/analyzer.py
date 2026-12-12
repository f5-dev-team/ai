"""문서 분석 함수의 형태.

분석 함수는 요청을 받아 조건 목록을 돌려주는 동기 함수다.
서버는 SourceAnalyzer를 쓴다. 요청을 출처별 텍스트(AnalysisInput)로 바꾼 뒤 조건 추출 함수에 넘긴다.
서버의 조건 추출 함수는 LLM을 부르는 ConditionExtractor다(build_default_analyzer).
extract_nothing은 "추출 미완료, 조건 0개"를 돌려주는 기본값으로, 입력 연결만 볼 때 쓴다.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from src.common import config
from src.service.modules.document.repository import DocumentRepository
from src.service.modules.document_analysis.llm import (
    MOCK_PROVIDER,
    UnavailableLlmClient,
    build_llm_client,
    resolve_provider,
)
from src.service.modules.document_analysis.period import ApplicationPeriod
from src.service.modules.document_analysis.schemas import DocumentAnalysisRequest, Requirement
from src.service.modules.document_analysis.sources import AnalysisInput, SourceLoader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnalysisOutput:
    requirements_complete: bool
    requirements: list[Requirement] = field(default_factory=list)
    # 신청 기간. 구절을 찾지 못했으면 None이다. requirements_complete와는 관계없다.
    application_period: ApplicationPeriod | None = None


AnalyzeFn = Callable[[DocumentAnalysisRequest], AnalysisOutput]
ExtractFn = Callable[[AnalysisInput], AnalysisOutput]
# 읽은 출처를 넘겨받는 함수(색인 적재). 맡기기만 하고 바로 돌아와야 한다.
SourcesFn = Callable[[AnalysisInput], object]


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

    def __init__(
        self,
        loader: SourceLoader,
        extract: ExtractFn = extract_nothing,
        on_sources: SourcesFn | None = None,
    ) -> None:
        self._loader = loader
        self._extract = extract
        self._on_sources = on_sources

    def __call__(self, request: DocumentAnalysisRequest) -> AnalysisOutput:
        analysis_input = self._loader.load(request)
        if not analysis_input.sources:
            # 읽은 것이 없는데 COMPLETED(빈 결과)를 주면 Backend가 그 공고를 READY로 만든다.
            # FAILED로 끝내 Backend가 CONDITION_EXTRACTION_FAILED로 처리하게 한다.
            raise NoUsableSourceError(
                f"읽을 수 있는 출처가 없습니다 skipped={len(analysis_input.skipped)}"
            )
        self._hand_over_sources(analysis_input)
        output = self._extract(analysis_input)
        if analysis_input.skipped and output.requirements_complete:
            # 읽지 못한 첨부가 있으면 조건이 빠졌을 수 있다.
            return replace(output, requirements_complete=False)
        return output

    def _hand_over_sources(self, analysis_input: AnalysisInput) -> None:
        """읽은 출처를 색인 적재에 넘긴다. 여기서 무슨 일이 나도 조건 추출은 그대로 진행한다."""
        if self._on_sources is None:
            return
        try:
            self._on_sources(analysis_input)
        except Exception as exc:
            # 오류 메시지에는 공고 본문이 섞일 수 있어 종류만 남긴다.
            logger.warning(
                "출처를 색인 적재에 넘기지 못함 scholarshipId=%s version=%s errorType=%s",
                analysis_input.scholarship_id,
                analysis_input.scholarship_version,
                type(exc).__name__,
            )


def build_default_analyzer(on_sources: SourcesFn | None = None) -> SourceAnalyzer:
    """서버용 분석기. S3 저장소와 LLM SDK는 처음 쓸 때 만든다.

    on_sources를 주면 출처를 읽을 때마다 그 함수에 넘긴다(색인 적재).
    """
    # extractor가 이 모듈의 AnalysisOutput을 import하므로 여기서 import한다(순환 import 방지).
    from src.service.modules.document_analysis.extractor import ConditionExtractor

    provider = resolve_provider(config.LLM_PROVIDER)
    llm = build_llm_client(provider, config.LLM_MODEL, config.LLM_REASONING_EFFORT)
    is_mock = provider == MOCK_PROVIDER
    if is_mock:
        logger.warning(
            "LLM_PROVIDER=mock: LLM을 부르지 않습니다. 조건은 항상 0개이고 "
            "requirementsComplete=false로 응답합니다. 운영 Backend에 연결하지 마세요"
        )
    elif isinstance(llm, UnavailableLlmClient):
        # 값은 남기지 않는다. 잘못 붙여 넣은 키일 수도 있다.
        logger.error(
            "LLM_PROVIDER 값을 알 수 없습니다(openai 또는 mock). 모든 분석이 FAILED로 끝납니다"
        )
    extract = ConditionExtractor(llm, always_incomplete=is_mock)
    return SourceAnalyzer(SourceLoader(store_factory=DocumentRepository), extract, on_sources)
