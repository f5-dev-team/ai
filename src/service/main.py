import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.common import config
from src.service.api.condition_analyses import router as condition_analyses_router
from src.service.api.document_analyses import router as document_analyses_router
from src.service.api.health import router as health_router
from src.service.modules.condition_analysis.ingest import SourceIndexer
from src.service.modules.condition_analysis.opinions import DailyCallLimit, EvidenceOpinions
from src.service.modules.condition_analysis.service import ConditionAnalyzeFn, ConditionAnalyzer
from src.service.modules.condition_analysis.setup import build_default_index
from src.service.modules.document_analysis.analyzer import (
    AnalyzeFn,
    analyze_placeholder,
    build_default_analyzer,
)
from src.service.modules.document_analysis.jobs import AnalysisJobs
from src.service.modules.document_analysis.llm import build_llm_client


def configure_logging() -> None:
    """앱 로거가 INFO 이상을 출력하게 한다. 이미 설정돼 있으면 아무것도 바꾸지 않는다.

    uvicorn은 앱 로거를 설정하지 않는다. 서버가 뜰 때 남기는 로그(색인 준비 등)가 버려지지 않도록
    앱을 조립하기 전에 부른다.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def create_app(
    analyze: AnalyzeFn = analyze_placeholder,
    clock: Callable[[], float] = time.monotonic,
    condition_analyze: ConditionAnalyzeFn | None = None,
    on_shutdown: Sequence[Callable[[], None]] = (),
) -> FastAPI:
    """앱을 만든다. 테스트에서는 분석 함수와 시계를 바꿔 넣을 수 있다.

    condition_analyze를 주지 않으면 색인이 없는 분석기를 쓴다. 모든 condition-analyses 요청이
    404로 끝나고, Backend는 그 조건을 의견 없이 확인 필요로 둔다.
    on_shutdown의 함수들은 서버가 내려갈 때 부른다(색인 적재 스레드 정리).
    """
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # 서버가 뜰 때 작업 저장소와 분석 전용 스레드를 만들고, 내려갈 때 정리한다.
        jobs = AnalysisJobs(analyze=analyze, clock=clock)
        app.state.analysis_jobs = jobs
        try:
            yield
        finally:
            jobs.shutdown()
            for stop in on_shutdown:
                stop()

    app = FastAPI(
        title="Scholarship AI Service",
        description="장학금 추천 시스템 AI Service API",
        version="0.1.0",
        lifespan=lifespan,
    )

    # 조건 분석기는 시작·종료 때 할 일이 없어 lifespan 밖에서 넣는다.
    app.state.condition_analyzer = condition_analyze or ConditionAnalyzer()
    app.include_router(health_router)
    app.include_router(document_analyses_router)
    app.include_router(condition_analyses_router)
    return app


def build_default_app() -> FastAPI:
    """서버용 앱. 본문과 S3 첨부를 읽는 분석기를 쓰고, 색인이 있으면 읽은 출처를 색인에 넣는다."""
    # 색인을 열 때 남기는 로그가 보이도록 로그 설정을 먼저 한다.
    configure_logging()
    index = build_default_index()
    if index is None:
        return create_app(analyze=build_default_analyzer())
    indexer = SourceIndexer(index)
    # 조건 의견용 모델은 따로 정할 수 있다(없으면 조건 추출과 같다). SDK는 처음 부를 때 만든다.
    opinions = EvidenceOpinions(
        index,
        build_llm_client(
            config.LLM_PROVIDER,
            config.CONDITION_LLM_MODEL,
            config.CONDITION_LLM_REASONING_EFFORT,
        ),
        call_limit=DailyCallLimit(config.CONDITION_DAILY_LLM_CALL_LIMIT),
    )
    return create_app(
        analyze=build_default_analyzer(on_sources=indexer.submit),
        condition_analyze=ConditionAnalyzer(index, opinions=opinions),
        on_shutdown=[indexer.shutdown, opinions.shutdown],
    )


# 테스트는 create_app()에 가짜 분석 함수를 넘긴다.
app = build_default_app()
