"""document-analyses 작업이 읽은 출처를 색인에 넣는다.

조건 추출과 따로 돈다. 색인 적재는 별도 스레드 하나에서 하고, 맡긴 쪽은 기다리지 않는다.
document-analyses 응답은 색인에 의존하지 않기 때문이다.

- 적재가 느리거나 실패해도 조건 추출의 결과와 시간은 그대로다.
- 실패하면 그 공고·버전의 색인이 없는 채로 남는다. condition-analyses는 404를 주고 Backend는
  그 조건을 의견 없이 둔다. 다음 재분석 때 다시 넣는다.

로그에는 수와 시간, 오류의 종류만 남긴다. 공고 본문과 문서 경로는 남기지 않는다.
"""

import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Protocol

from src.service.modules.condition_analysis.chunker import Chunk, split_sources
from src.service.modules.condition_analysis.embedding import EmbeddingError
from src.service.modules.document_analysis.sources import AnalysisInput

logger = logging.getLogger(__name__)


class ChunkStore(Protocol):
    def replace(
        self, scholarship_id: str, scholarship_version: int, chunks: Sequence[Chunk]
    ) -> int: ...


class SourceIndexer:
    def __init__(self, store: ChunkStore, clock: Callable[[], float] = time.monotonic) -> None:
        self._store = store
        self._clock = clock
        # 작업자 1개: 색인 쓰기를 순서대로 한다. 같은 공고의 두 버전이 함께 들어와도 섞이지 않는다.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chunk-index")

    def submit(self, analysis_input: AnalysisInput) -> Future[int] | None:
        """색인 적재를 맡기고 바로 돌아온다. 맡기지 못했으면 None."""
        try:
            return self._executor.submit(self.index, analysis_input)
        except Exception as exc:  # 서버가 내려가는 중이면 새 작업을 받지 않는다
            logger.warning(
                "색인 적재를 맡기지 못함 scholarshipId=%s version=%s errorType=%s",
                analysis_input.scholarship_id,
                analysis_input.scholarship_version,
                type(exc).__name__,
            )
            return None

    def index(self, analysis_input: AnalysisInput) -> int:
        """출처를 chunk로 나눠 색인에 넣는다. 넣은 chunk 수. 실패하면 0이고 예외를 내지 않는다."""
        started = self._clock()
        scholarship_id = analysis_input.scholarship_id
        version = analysis_input.scholarship_version
        try:
            chunks = split_sources(analysis_input.sources)
            stored = self._store.replace(scholarship_id, version, chunks)
        except Exception as exc:
            # 오류 메시지에는 공고 본문이 섞일 수 있어 종류만 남긴다.
            error_type = exc.error_type if isinstance(exc, EmbeddingError) else type(exc).__name__
            logger.warning(
                "색인 적재 실패 scholarshipId=%s version=%s errorType=%s seconds=%.3f",
                scholarship_id,
                version,
                error_type,
                self._clock() - started,
            )
            return 0
        logger.info(
            "색인 적재 완료 scholarshipId=%s version=%s sources=%d chunks=%d seconds=%.3f",
            scholarship_id,
            version,
            len(analysis_input.sources),
            stored,
            self._clock() - started,
        )
        return stored

    def shutdown(self) -> None:
        """대기 중인 적재는 취소하고, 실행 중인 적재는 기다리지 않는다."""
        self._executor.shutdown(wait=False, cancel_futures=True)
