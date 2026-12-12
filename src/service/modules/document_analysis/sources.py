"""분석 요청을 출처별 텍스트로 바꾼다.

출처는 공고 본문(sourceText)과 첨부(documents[].objectKey)다. 첨부는 S3에서 임시 폴더로 받아
PDF·HWP·HWPX로 읽고, 끝나면 임시 폴더를 지운다. 한 첨부가 실패하면 그 첨부만 건너뛰고 이유를 남긴다.

결과(AnalysisInput)는 조건 추출 단계가 받는 유일한 입력이다. 텍스트는 추출한 그대로 둔다.
인용문이 원문에 있는지 볼 때는 양쪽을 normalize_whitespace로 맞춘 뒤 비교한다.

로그에는 본문 텍스트, objectKey, 예외 메시지를 남기지 않는다. 메시지에 경로나 본문이 섞일 수 있다.
"""

import logging
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Protocol

from botocore.exceptions import ClientError

from src.service.modules.document.parser import DocumentParser
from src.service.modules.document.repository import StorageNotConfiguredError
from src.service.modules.document_analysis.period import parse_published_date
from src.service.modules.document_analysis.schemas import DocumentAnalysisRequest

logger = logging.getLogger(__name__)

# 첨부를 받고 읽는 데 쓰는 시간 한도(초). 넘으면 남은 첨부는 받지 않는다.
# 분석 마감(100초)에 걸리면 빈 결과로 끝나 공고가 READY가 되므로, 조건 추출 시간도 남겨 둔다.
DEFAULT_TIME_BUDGET_SECONDS = 30.0

# Backend AnalysisExecution.normalize의 [\p{Z}\s]+와 같은 문자 집합.
# Java의 \s는 [ \t\n\x0B\f\r]뿐이고, Python re의 \s는 이보다 넓어서 직접 적는다.
# \p{Z} = Zs(공백류) + Zl(줄 구분자) + Zp(문단 구분자)
_BACKEND_WHITESPACE = re.compile(
    "[ \t\n\x0b\f\r\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+"
)
# 치환 뒤 Java String.strip()이 앞뒤에서 더 지우는 문자(공백 외에 \x1c~\x1f)
_JAVA_STRIP_CHARS = " \x1c\x1d\x1e\x1f"


def collapse_whitespace(text: str) -> str:
    """Backend가 공백으로 보는 문자의 연속을 공백 하나로 바꾼다. 앞뒤는 지우지 않는다."""
    return _BACKEND_WHITESPACE.sub(" ", text)


def normalize_whitespace(text: str) -> str:
    """줄바꿈·연속 공백을 공백 하나로 바꾸고 앞뒤 공백을 지운다(Backend 인용문 대조와 같은 규칙)."""
    return collapse_whitespace(text).strip(_JAVA_STRIP_CHARS)


class SourceKind(StrEnum):
    BODY = "BODY"
    PDF = "PDF"
    HWP = "HWP"
    HWPX = "HWPX"


class SkipReason(StrEnum):
    UNSUPPORTED_TYPE = "UNSUPPORTED_TYPE"
    STORAGE_NOT_CONFIGURED = "STORAGE_NOT_CONFIGURED"
    STORAGE_UNAVAILABLE = "STORAGE_UNAVAILABLE"
    TIME_BUDGET_EXCEEDED = "TIME_BUDGET_EXCEEDED"
    DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
    PARSE_FAILED = "PARSE_FAILED"
    NO_TEXT = "NO_TEXT"


_KIND_BY_SUFFIX = {
    ".pdf": SourceKind.PDF,
    ".hwp": SourceKind.HWP,
    ".hwpx": SourceKind.HWPX,
}


@dataclass(frozen=True)
class SourcePage:
    # PDF는 1부터 센 페이지 번호. 본문·HWP·HWPX는 페이지를 알 수 없어 None
    page: int | None
    text: str


@dataclass(frozen=True)
class SourceDocument:
    # 본문은 None, 첨부는 요청에서 받은 documentId 문자열 그대로
    document_id: str | None
    kind: SourceKind
    # 텍스트가 빈 PDF 페이지는 빠진다. 남은 페이지의 번호는 원래 번호 그대로다.
    pages: tuple[SourcePage, ...]

    @property
    def char_count(self) -> int:
        return sum(len(page.text) for page in self.pages)

    @property
    def page_count(self) -> int:
        return len(self.pages)


@dataclass(frozen=True)
class SkippedDocument:
    document_id: str
    reason: SkipReason
    # 예외 클래스 이름. S3 오류(ClientError)면 오류 코드(예: 404, AccessDenied)
    error_type: str | None = None


@dataclass(frozen=True)
class AnalysisInput:
    scholarship_id: str
    scholarship_version: int
    # 본문이 있으면 맨 앞, 그다음 요청 순서대로 첨부
    sources: tuple[SourceDocument, ...]
    skipped: tuple[SkippedDocument, ...]
    # 입력을 읽기 시작한 시각(SourceLoader의 clock 기준). 조건 추출이 남은 시간을 셀 때 쓴다.
    started_at: float
    # 게시일과 제목. 신청 기간의 연도를 정할 때만 쓴다. 요청에 없거나 형식이 틀리면 None
    published_date: date | None = None
    title: str | None = None


class ObjectStore(Protocol):
    def download_file(self, key: str, destination: str | Path) -> Path: ...


ParsePagesFn = Callable[[Path], list[tuple[int | None, str]]]


@dataclass
class _RequestContext:
    """요청 하나를 읽는 동안만 쓰는 상태."""

    workdir: Path
    started: float
    # 저장소를 만들지 못한 오류 유형. 이 요청의 남은 첨부는 다시 시도하지 않고 건너뛴다.
    store_error: str | None = None


class SourceLoader:
    def __init__(
        self,
        store_factory: Callable[[], ObjectStore],
        *,
        time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        temp_root: Path | None = None,
        parse_pages: ParsePagesFn = DocumentParser.parse_pages,
    ) -> None:
        # 저장소(S3 client)는 첫 첨부를 받을 때 만든다.
        # 서버 기동이나 본문만 있는 요청에서는 만들지 않는다.
        self._store_factory = store_factory
        self._store: ObjectStore | None = None
        self._storage_not_configured = False
        self._time_budget_seconds = time_budget_seconds
        self._clock = clock
        self._temp_root = temp_root
        self._parse_pages = parse_pages

    def load(self, request: DocumentAnalysisRequest) -> AnalysisInput:
        started = self._clock()
        sources: list[SourceDocument] = []
        skipped: list[SkippedDocument] = []

        text = request.source_text
        if text is not None and text.strip():
            body = SourceDocument(None, SourceKind.BODY, (SourcePage(None, text),))
            sources.append(body)
            logger.info(
                "출처 준비 documentId=- type=BODY pages=- chars=%d", body.char_count
            )

        if request.documents:
            # with 블록을 나가면 예외가 나도 임시 폴더와 받은 파일이 지워진다.
            with tempfile.TemporaryDirectory(
                prefix="doc-analysis-", dir=self._temp_root
            ) as workdir:
                context = _RequestContext(workdir=Path(workdir), started=started)
                for index, document in enumerate(request.documents):
                    result = self._load_attachment(
                        index, document.document_id, document.object_key, context
                    )
                    if isinstance(result, SourceDocument):
                        sources.append(result)
                    else:
                        skipped.append(result)

        logger.info(
            "입력 준비 완료 scholarshipId=%s version=%s sources=%d skipped=%d totalChars=%d "
            "totalSeconds=%.3f",
            request.scholarship_id,
            request.scholarship_version,
            len(sources),
            len(skipped),
            sum(source.char_count for source in sources),
            self._clock() - started,
        )
        published_date = parse_published_date(request.published_date)
        if request.published_date is not None and published_date is None:
            # 게시일은 참고 값이다. 형식이 틀려도 분석은 계속하고 게시일 없이 연도를 정한다.
            logger.warning(
                "publishedDate 형식 오류: 게시일 없이 진행 scholarshipId=%s version=%s",
                request.scholarship_id,
                request.scholarship_version,
            )
        title = request.title.strip() if request.title is not None else ""
        return AnalysisInput(
            scholarship_id=request.scholarship_id,
            scholarship_version=request.scholarship_version,
            sources=tuple(sources),
            skipped=tuple(skipped),
            started_at=started,
            published_date=published_date,
            title=title or None,
        )

    def _load_attachment(
        self,
        index: int,
        document_id: str,
        object_key: str,
        context: _RequestContext,
    ) -> SourceDocument | SkippedDocument:
        suffix = PurePosixPath(object_key).suffix.lower()
        kind = _KIND_BY_SUFFIX.get(suffix)
        if kind is None:
            return self._skip(document_id, SkipReason.UNSUPPORTED_TYPE)

        elapsed = self._clock() - context.started
        if elapsed >= self._time_budget_seconds:
            return self._skip(
                document_id, SkipReason.TIME_BUDGET_EXCEEDED, elapsed_seconds=elapsed
            )

        store = self._get_store(document_id, context)
        if isinstance(store, SkippedDocument):
            return store

        # 파일 이름에 objectKey를 쓰지 않는다. HWP 라이브러리가 경로를 로그에 남긴다.
        destination = context.workdir / f"{index}{suffix}"
        download_started = self._clock()
        try:
            store.download_file(object_key, destination)
        except Exception as exc:  # S3 오류, 네트워크 오류 모두 이 문서만 건너뛴다
            return self._skip(
                document_id,
                SkipReason.DOWNLOAD_FAILED,
                error_type=_error_type(exc),
                download_seconds=self._clock() - download_started,
            )
        download_seconds = self._clock() - download_started

        parse_started = self._clock()
        try:
            raw_pages = self._parse_pages(destination)
        except Exception as exc:  # 깨진 파일, 암호 걸린 HWP 등
            return self._skip(
                document_id,
                SkipReason.PARSE_FAILED,
                error_type=_error_type(exc),
                download_seconds=download_seconds,
            )
        parse_seconds = self._clock() - parse_started

        pages = tuple(
            SourcePage(page, page_text.strip())
            for page, page_text in raw_pages
            if page_text and page_text.strip()
        )
        if not pages:
            return self._skip(
                document_id, SkipReason.NO_TEXT, download_seconds=download_seconds
            )

        source = SourceDocument(document_id, kind, pages)
        logger.info(
            "출처 준비 documentId=%s type=%s pages=%s chars=%d downloadSeconds=%.3f "
            "parseSeconds=%.3f",
            document_id,
            kind.value,
            source.page_count if kind is SourceKind.PDF else "-",
            source.char_count,
            download_seconds,
            parse_seconds,
        )
        return source

    def _get_store(
        self, document_id: str, context: _RequestContext
    ) -> ObjectStore | SkippedDocument:
        """저장소를 돌려준다. 만들 수 없으면 이 첨부를 건너뛴 결과를 돌려준다."""
        if self._store is not None:
            return self._store
        if self._storage_not_configured:
            return self._skip(document_id, SkipReason.STORAGE_NOT_CONFIGURED)
        if context.store_error is not None:
            return self._skip(
                document_id, SkipReason.STORAGE_UNAVAILABLE, error_type=context.store_error
            )
        try:
            self._store = self._store_factory()
        except StorageNotConfiguredError:
            # 설정 값이라 서버를 다시 띄우기 전에는 바뀌지 않는다. 프로세스 동안 기억한다.
            self._storage_not_configured = True
            logger.warning("S3_BUCKET_NAME이 설정되지 않아 첨부를 읽지 않음")
            return self._skip(document_id, SkipReason.STORAGE_NOT_CONFIGURED)
        except Exception as exc:  # client 생성 오류 등. 본문과 앞서 읽은 출처는 유지한다
            # 일시적일 수 있어 이 요청 안에서만 기억한다. 다음 요청은 다시 시도한다.
            # 메시지에는 설정 값이 섞일 수 있어 오류 유형만 남긴다.
            context.store_error = _error_type(exc)
            logger.warning(
                "S3 저장소를 만들지 못해 이 요청의 첨부를 읽지 않음 errorType=%s",
                context.store_error,
            )
            return self._skip(
                document_id, SkipReason.STORAGE_UNAVAILABLE, error_type=context.store_error
            )
        return self._store

    @staticmethod
    def _skip(
        document_id: str,
        reason: SkipReason,
        *,
        error_type: str | None = None,
        download_seconds: float | None = None,
        elapsed_seconds: float | None = None,
    ) -> SkippedDocument:
        details = ""
        if error_type is not None:
            details += f" errorType={error_type}"
        if download_seconds is not None:
            details += f" downloadSeconds={download_seconds:.3f}"
        if elapsed_seconds is not None:
            details += f" elapsedSeconds={elapsed_seconds:.3f}"
        logger.warning("문서 건너뜀 documentId=%s reason=%s%s", document_id, reason.value, details)
        return SkippedDocument(document_id, reason, error_type)


def _error_type(exc: Exception) -> str:
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code")
        if code:
            return str(code)
    return type(exc).__name__
