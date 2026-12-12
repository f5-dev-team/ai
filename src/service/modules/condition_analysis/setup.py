"""서버용 색인을 환경변수에서 만든다.

색인을 쓰지 않는 경우(CHROMA_DIR 없음, LLM_PROVIDER가 openai가 아님, 색인 폴더를 열지 못함)에는
None을 돌려준다. 그때 서버는 색인을 만들지 않고 condition-analyses는 모든 요청에 404를 준다.
document-analyses는 영향을 받지 않는다.
"""

import logging

from src.common import config
from src.service.modules.condition_analysis.embedding import OpenAiEmbedder
from src.service.modules.condition_analysis.index import ChromaIndex
from src.service.modules.document_analysis.llm import DEFAULT_PROVIDER, resolve_provider

logger = logging.getLogger(__name__)


def build_default_index() -> ChromaIndex | None:
    directory = (config.CHROMA_DIR or "").strip()
    if not directory:
        logger.info("CHROMA_DIR이 비어 있어 공고 원문 색인을 만들지 않습니다")
        return None
    if resolve_provider(config.LLM_PROVIDER) != DEFAULT_PROVIDER:
        # mock 제공자는 외부 API를 부르지 않는다. 임베딩도 부르지 않는다.
        logger.warning("LLM_PROVIDER가 openai가 아니어서 공고 원문 색인을 만들지 않습니다")
        return None
    index = ChromaIndex(directory, OpenAiEmbedder(config.EMBEDDING_MODEL))
    try:
        # 폴더 권한이나 저장 파일 문제는 첫 요청이 아니라 서버가 뜰 때 드러나게 한다.
        chunks = index.count()
    except Exception as exc:
        logger.error(
            "공고 원문 색인을 열지 못했습니다. 색인 없이 실행합니다 errorType=%s",
            type(exc).__name__,
        )
        return None
    logger.info("공고 원문 색인 준비 chunks=%d embeddingModel=%s", chunks, config.EMBEDDING_MODEL)
    return index
