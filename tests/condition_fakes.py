"""조건 분석 테스트용 가짜 임베딩. 네트워크와 실제 키를 쓰지 않는다."""

import hashlib
import math
from collections.abc import Sequence

from src.service.modules.condition_analysis.embedding import EmbeddingError

DIMENSIONS = 64


class FakeEmbedder:
    """글자 두 개씩 묶어 센 수로 벡터를 만든다. 같은 글자가 많이 겹칠수록 가깝다.

    실행마다 결과가 같다. 호출을 기록하고, fail을 주면 EmbeddingError를 낸다.
    """

    def __init__(self, model: str = "fake-embedding", fail: bool = False) -> None:
        self.model = model
        self.fail = fail
        self.calls: list[list[str]] = []
        self.timeouts: list[float | None] = []

    def embed(self, texts: Sequence[str], timeout: float | None = None) -> list[list[float]]:
        self.calls.append(list(texts))
        self.timeouts.append(timeout)
        if self.fail:
            raise EmbeddingError("FakeFailure")
        return [_vector(text) for text in texts]


def _vector(text: str) -> list[float]:
    counts = [0.0] * DIMENSIONS
    compact = "".join(text.split())
    for index in range(len(compact) - 1):
        digest = hashlib.md5(compact[index : index + 2].encode("utf-8")).digest()
        counts[digest[0] % DIMENSIONS] += 1.0
    length = math.sqrt(sum(value * value for value in counts)) or 1.0
    return [value / length for value in counts]
