"""공고 원문 chunk의 색인(Chroma).

- 열쇠는 scholarshipId + scholarshipVersion이다. 새 버전을 다 넣은 뒤에 그 공고의 옛 버전을 지운다.
- 저장 위치는 서버 디스크의 폴더 하나다(PersistentClient). 서버를 껐다 켜도 남는다.
  uvicorn 워커를 1개로 실행한다는 전제다. 여러 프로세스가 같은 폴더를 쓰면 안전하지 않다.
- 벡터는 항상 직접 넘긴다. Chroma는 벡터 없이 글만 받으면 기본 모델(영어용)을 내려받아
  임베딩한다. 그 경로를 쓰지 않는다.
- Chroma의 사용 통계 전송을 끈다(client_settings).

chromadb는 처음 쓸 때 import한다. 색인을 쓰지 않는 서버와 테스트는 import 비용을 내지 않는다.
로그에는 수와 시간만 남긴다.
"""

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.service.modules.condition_analysis.chunker import Chunk
from src.service.modules.condition_analysis.embedding import Embedder

COLLECTION_NAME = "scholarship_chunks"
# Chroma의 metadata에는 None을 넣을 수 없다. 본문은 빈 문자열, 페이지를 모르면 0으로 적는다.
_BODY = ""
_NO_PAGE = 0


def client_settings() -> Any:
    """Chroma 클라이언트 설정. 사용 통계와 추적 정보를 밖으로 보내지 않는다."""
    from chromadb.config import Settings

    return Settings(
        # 익명 사용 통계
        anonymized_telemetry=False,
        # OpenTelemetry 추적. Chroma는 단계가 none이면 추적을 내보내는 장치를 만들지 않는다.
        # 환경변수(CHROMA_OTEL_...)에 값이 있어도 여기서 끈다.
        chroma_otel_granularity="none",
        chroma_otel_collection_endpoint="",
    )


def _create_client(path: Path) -> Any:
    import chromadb

    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path), settings=client_settings())


class ChromaIndex:
    def __init__(
        self,
        path: str | Path,
        embedder: Embedder,
        client_factory: Callable[[Path], Any] = _create_client,
    ) -> None:
        self._path = Path(path)
        self._embedder = embedder
        self._client_factory = client_factory
        self._collection: Any = None
        # 색인 적재 스레드와 요청 스레드가 함께 쓴다. 호출이 짧아 하나씩 처리한다.
        self._lock = threading.Lock()

    # ---------- 넣기 ----------

    def replace(
        self, scholarship_id: str, scholarship_version: int, chunks: Sequence[Chunk]
    ) -> int:
        """그 공고·버전의 chunk를 넣고, 같은 공고의 옛 버전을 지운다. 넣은 수를 돌려준다.

        임베딩이 실패하면 EmbeddingError가 나고 색인은 바뀌지 않는다.
        """
        if not chunks:
            return 0
        # 임베딩은 잠금 밖에서 한다. 외부 호출이라 오래 걸릴 수 있다.
        vectors = self._embedder.embed([_embedding_text(chunk) for chunk in chunks])
        with self._lock:
            collection = self._get_collection()
            # 같은 버전을 다시 넣는 경우(재시도): chunk 수가 줄었을 수 있어 먼저 비운다.
            collection.delete(where=_where(scholarship_id, scholarship_version))
            collection.add(
                ids=[f"{scholarship_id}:{scholarship_version}:{chunk.order}" for chunk in chunks],
                embeddings=vectors,
                documents=[chunk.text for chunk in chunks],
                metadatas=[
                    _metadata(scholarship_id, scholarship_version, chunk, self._embedder.model)
                    for chunk in chunks
                ],
            )
            collection.delete(
                where={
                    "$and": [
                        {"scholarshipId": scholarship_id},
                        {"version": {"$lt": scholarship_version}},
                    ]
                }
            )
        return len(chunks)

    # ---------- 찾기 ----------

    def has(self, scholarship_id: str, scholarship_version: int) -> bool:
        with self._lock:
            found = self._get_collection().get(
                where=_where(scholarship_id, scholarship_version), limit=1, include=[]
            )
        return bool(found["ids"])

    def chunks(self, scholarship_id: str, scholarship_version: int) -> list[Chunk]:
        """그 공고·버전의 chunk 전부를 순서대로."""
        with self._lock:
            found = self._get_collection().get(
                where=_where(scholarship_id, scholarship_version),
                include=["documents", "metadatas"],
            )
        return sorted(
            (
                _to_chunk(document, metadata)
                for document, metadata in zip(found["documents"], found["metadatas"], strict=True)
            ),
            key=lambda chunk: chunk.order,
        )

    def search(
        self,
        scholarship_id: str,
        scholarship_version: int,
        queries: Sequence[str],
        limit: int,
        timeout: float | None = None,
    ) -> list[list[Chunk]]:
        """질의마다 뜻이 가까운 chunk를 가까운 순서로. 그 공고·버전 안에서만 찾는다.

        질의 전체를 임베딩 요청 한 번에 담아 보낸다(질의가 많으면 임베딩 쪽에서 나눠 보낸다).
        timeout은 그 임베딩 전체에 쓸 수 있는 시간이다. 임베딩이 실패하면 EmbeddingError.
        """
        if not queries:
            return []
        vectors = self._embedder.embed(list(queries), timeout)
        with self._lock:
            found = self._get_collection().query(
                query_embeddings=vectors,
                n_results=limit,
                where={
                    "$and": [
                        {"scholarshipId": scholarship_id},
                        {"version": scholarship_version},
                        # 다른 모델로 만든 벡터와는 거리를 잴 수 없다.
                        {"embeddingModel": self._embedder.model},
                    ]
                },
                include=["documents", "metadatas"],
            )
        return [
            [
                _to_chunk(document, metadata)
                for document, metadata in zip(documents, metadatas, strict=True)
            ]
            for documents, metadatas in zip(found["documents"], found["metadatas"], strict=True)
        ]

    def count(self) -> int:
        """색인에 든 chunk 전체 수(기동 로그와 운영 확인용)."""
        with self._lock:
            return int(self._get_collection().count())

    # ---------- 내부 ----------

    def _get_collection(self) -> Any:
        # 호출하는 쪽이 잠금을 잡고 있다.
        if self._collection is None:
            client = self._client_factory(self._path)
            # embedding_function=None: 기본 임베딩 함수를 이 컬렉션에 붙이지 않는다.
            self._collection = client.get_or_create_collection(
                COLLECTION_NAME, embedding_function=None, metadata={"hnsw:space": "cosine"}
            )
        return self._collection


def _where(scholarship_id: str, scholarship_version: int) -> dict[str, Any]:
    return {"$and": [{"scholarshipId": scholarship_id}, {"version": scholarship_version}]}


def _embedding_text(chunk: Chunk) -> str:
    """임베딩에 넣는 글. 제목을 앞에 붙여 그 chunk가 무엇에 관한 글인지 알려 준다."""
    if chunk.heading and not chunk.text.startswith(chunk.heading):
        return f"{chunk.heading}\n{chunk.text}"
    return chunk.text


def _metadata(
    scholarship_id: str, scholarship_version: int, chunk: Chunk, embedding_model: str
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "scholarshipId": scholarship_id,
        "version": scholarship_version,
        "documentId": chunk.document_id or _BODY,
        "page": chunk.page or _NO_PAGE,
        "order": chunk.order,
        "heading": chunk.heading,
        # 모델이 바뀌면 벡터의 차원과 뜻이 달라진다. 검색 때 같은 모델의 것만 본다.
        "embeddingModel": embedding_model,
    }
    if chunk.gap is not None:
        # 앞 chunk와의 사이에 원문에 있던 글. 이웃 chunk를 이을 때 이 값을 쓴다.
        metadata["gap"] = chunk.gap
    return metadata


def _to_chunk(document: str, metadata: dict[str, Any]) -> Chunk:
    return Chunk(
        document_id=metadata["documentId"] or None,
        page=metadata["page"] or None,
        order=int(metadata["order"]),
        text=document,
        heading=metadata.get("heading") or "",
        # 이 값을 저장하기 전에 만든 색인에는 없다. 없으면 이웃과 잇지 않는다.
        gap=metadata.get("gap"),
    )
