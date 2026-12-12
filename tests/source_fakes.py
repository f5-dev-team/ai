"""출처 읽기 테스트용 가짜 S3와 테스트 문서 생성기.

네트워크와 실제 키를 쓰지 않는다. 테스트 문서는 tmp_path에 그때그때 만든다.
"""

import shutil
import zipfile
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pymupdf
from botocore.exceptions import ClientError

from src.service.modules.document_analysis.sources import (
    AnalysisInput,
    SkippedDocument,
    SourceDocument,
    SourceKind,
    SourcePage,
)


class FakeStore:
    """objectKey → 로컬 파일 또는 예외. 다운로드 호출을 기록한다."""

    def __init__(
        self,
        files: dict[str, Path | Exception] | None = None,
        on_download: Callable[[str], None] | None = None,
    ) -> None:
        self.files = files or {}
        self.on_download = on_download
        self.calls: list[tuple[str, Path]] = []

    def download_file(self, key: str, destination: str | Path) -> Path:
        destination = Path(destination)
        self.calls.append((key, destination))
        if self.on_download is not None:
            self.on_download(key)
        source = self.files.get(key)
        if source is None:
            raise client_error("404")
        if isinstance(source, Exception):
            raise source
        shutil.copyfile(source, destination)
        return destination


def client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "fake"}}, "HeadObject")


def body_source(text: str) -> SourceDocument:
    return SourceDocument(None, SourceKind.BODY, (SourcePage(None, text),))


def pdf_source(document_id: str, pages: list[str]) -> SourceDocument:
    """파일 없이 만드는 PDF 출처. 페이지 번호는 1부터."""
    return SourceDocument(
        document_id,
        SourceKind.PDF,
        tuple(SourcePage(number, text) for number, text in enumerate(pages, start=1)),
    )


def hwp_source(document_id: str, text: str) -> SourceDocument:
    return SourceDocument(document_id, SourceKind.HWP, (SourcePage(None, text),))


def make_input(
    *sources: SourceDocument,
    skipped: tuple[SkippedDocument, ...] = (),
    started_at: float = 1000.0,
    published_date: date | None = None,
    title: str | None = None,
) -> AnalysisInput:
    return AnalysisInput(
        scholarship_id="1001",
        scholarship_version=2,
        sources=tuple(sources),
        skipped=skipped,
        started_at=started_at,
        published_date=published_date,
        title=title,
    )


def make_pdf(path: Path, pages: list[str]) -> Path:
    """페이지마다 주어진 텍스트를 넣은 PDF. 빈 문자열이면 빈 페이지."""
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.save(path)
    document.close()
    return path


def make_hwpx(path: Path, paragraphs: list[str]) -> Path:
    """문단만 있는 최소 HWPX(zip + section XML)."""
    body = "".join(f"<hp:p><hp:run><hp:t>{text}</hp:t></hp:run></hp:p>" for text in paragraphs)
    section = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<hs:sec xmlns:hs="http://www.hancom.co.kr/hwpml/2011/section" '
        'xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph">'
        f"{body}</hs:sec>"
    )
    manifest = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<odf:manifest xmlns:odf="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0"/>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("META-INF/manifest.xml", manifest)
        archive.writestr("Contents/section0.xml", section)
    return path
