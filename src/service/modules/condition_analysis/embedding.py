"""글을 벡터로 바꾸는 임베딩 호출.

서버는 OpenAI 임베딩 API를 쓴다. API 키(OPENAI_API_KEY)는 openai SDK가 환경변수에서 직접 읽는다.
테스트는 가짜 Embedder를 넣는다. SDK는 처음 쓸 때 만든다.
"""

import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

# 임베딩 호출 한 번의 제한 시간(초). 색인 적재는 호출마다 이 시간을 쓴다.
# 조건 분석은 시간 예산이 짧아 embed()에 따로 준 시간을 쓴다.
EMBEDDING_TIMEOUT_SECONDS = 10.0
# 한 번에 보내는 글의 수. 공고 하나의 chunk는 보통 이보다 적다.
BATCH_SIZE = 96


class EmbeddingError(Exception):
    """임베딩을 만들지 못했다. 오류의 종류만 담는다(메시지에 글이 섞일 수 있다)."""

    def __init__(self, error_type: str) -> None:
        super().__init__(error_type)
        self.error_type = error_type


class Embedder(Protocol):
    model: str

    def embed(self, texts: Sequence[str], timeout: float | None = None) -> list[list[float]]:
        """글마다 벡터 하나를 같은 순서로 돌려준다. 실패하면 EmbeddingError.

        timeout을 주면 이 embed() 전체에 쓸 수 있는 시간이다(조건 분석은 시간 예산이 짧다).
        글이 많아 여러 번에 나눠 보낼 때도 합쳐서 이 시간을 넘지 않는다.
        """
        ...


def _create_openai_sdk() -> Any:
    from openai import OpenAI

    # SDK 자체 재시도를 끈다. 색인 적재는 다음 재분석 때 다시 하고, 조건 분석은 시간 예산이 짧다.
    return OpenAI(max_retries=0)


class OpenAiEmbedder:
    def __init__(
        self,
        model: str,
        sdk_factory: Callable[[], Any] = _create_openai_sdk,
        timeout: float = EMBEDDING_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model
        self._sdk_factory = sdk_factory
        self._timeout = timeout
        self._clock = clock
        self._sdk: Any = None
        # 색인 적재 스레드와 요청 스레드가 함께 쓴다.
        self._lock = threading.Lock()

    def embed(self, texts: Sequence[str], timeout: float | None = None) -> list[list[float]]:
        vectors: list[list[float]] = []
        started = self._clock()
        try:
            sdk = self._get_sdk()
            for start in range(0, len(texts), BATCH_SIZE):
                batch = list(texts[start : start + BATCH_SIZE])
                if timeout is None:
                    # 색인 적재: 호출마다 같은 제한 시간을 쓴다.
                    limit = self._timeout
                else:
                    # 조건 분석: 앞 호출들이 쓴 시간을 빼고 남은 시간만 준다.
                    limit = timeout - (self._clock() - started)
                    if limit <= 0:
                        raise TimeoutError
                response = sdk.embeddings.create(model=self.model, input=batch, timeout=limit)
                # 응답의 순서는 index로 확인한다.
                ordered = sorted(response.data, key=lambda item: item.index)
                vectors.extend(list(item.embedding) for item in ordered)
        except Exception as exc:
            raise EmbeddingError(type(exc).__name__) from None
        if len(vectors) != len(texts):
            raise EmbeddingError("VectorCountMismatch")
        return vectors

    def _get_sdk(self) -> Any:
        with self._lock:
            if self._sdk is None:
                self._sdk = self._sdk_factory()
            return self._sdk
