"""요청 → 출처별 텍스트(SourceLoader)와 공백 정규화를 확인한다. 가짜 S3만 쓴다."""

import logging
from datetime import date
from pathlib import Path

import pytest

from src.service.modules.document import parser as parser_module
from src.service.modules.document.repository import StorageNotConfiguredError
from src.service.modules.document_analysis.schemas import AnalysisDocument, DocumentAnalysisRequest
from src.service.modules.document_analysis.sources import (
    SkippedDocument,
    SkipReason,
    SourceKind,
    SourceLoader,
    SourcePage,
    normalize_whitespace,
)
from tests.fakes import FakeClock
from tests.source_fakes import FakeStore, client_error, make_hwpx, make_pdf

BODY = "2026-1학기 장학금 지급 안내 1. 지원 자격: 직전 학기 평점 4.5 만점 기준 3.5 이상"
SECRET_KEY = "scholarship-originals/secret-path/abc123.pdf"


def make_request(source_text: str | None = None, documents: list[tuple[str, str]] = ()):
    return DocumentAnalysisRequest(
        scholarship_id="1001",
        scholarship_version=2,
        source_text=source_text,
        documents=[
            AnalysisDocument(document_id=document_id, object_key=key)
            for document_id, key in documents
        ],
    )


@pytest.fixture
def temp_root(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    return root


@pytest.fixture
def files(tmp_path: Path) -> Path:
    folder = tmp_path / "files"
    folder.mkdir()
    return folder


def loader_with(store: FakeStore, temp_root: Path, **kwargs) -> SourceLoader:
    return SourceLoader(lambda: store, temp_root=temp_root, **kwargs)


# ---------- normalize_whitespace ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("직전 학기\n평점  3.5\t이상", "직전 학기 평점 3.5 이상"),
        ("  \n앞뒤 공백\r\n ", "앞뒤 공백"),
        ("가\u00a0나\u3000다\u2028라", "가 나 다 라"),
        ("", ""),
        (" \n\t ", ""),
    ],
)
def test_normalize_whitespace_matches_backend_rule(text, expected):
    assert normalize_whitespace(text) == expected


def test_normalize_whitespace_keeps_one_line_source_text():
    assert normalize_whitespace(BODY) == BODY
    assert normalize_whitespace(normalize_whitespace(BODY)) == BODY


# ---------- 본문 ----------


def test_body_only_request_becomes_one_body_source_without_storage(temp_root):
    def store_factory():
        raise AssertionError("본문만 있으면 저장소를 만들지 않는다")

    result = SourceLoader(store_factory, temp_root=temp_root).load(make_request(BODY))

    assert len(result.sources) == 1
    body = result.sources[0]
    assert body.document_id is None
    assert body.kind is SourceKind.BODY
    assert body.pages == (SourcePage(None, BODY),)
    assert result.skipped == ()
    assert (result.scholarship_id, result.scholarship_version) == ("1001", 2)


def test_blank_source_text_is_not_a_source(files, temp_root):
    pdf = make_pdf(files / "a.pdf", ["Eligibility GPA 3.5"])
    store = FakeStore({"k/a.pdf": pdf})

    result = loader_with(store, temp_root).load(make_request("   ", [("3001", "k/a.pdf")]))

    assert [source.kind for source in result.sources] == [SourceKind.PDF]


# ---------- PDF ----------


def test_pdf_pages_are_numbered_from_one_and_blank_pages_dropped(files, temp_root):
    pdf = make_pdf(files / "a.pdf", ["Page one text", "", "Page three text"])
    store = FakeStore({"k/a.pdf": pdf})

    result = loader_with(store, temp_root).load(make_request(BODY, [("3001", "k/a.pdf")]))

    assert [source.kind for source in result.sources] == [SourceKind.BODY, SourceKind.PDF]
    pdf_source = result.sources[1]
    assert pdf_source.document_id == "3001"
    assert [page.page for page in pdf_source.pages] == [1, 3]
    assert [page.text for page in pdf_source.pages] == ["Page one text", "Page three text"]
    assert pdf_source.page_count == 2
    assert pdf_source.char_count == len("Page one text") + len("Page three text")


def test_document_id_is_kept_exactly_as_received(files, temp_root):
    pdf = make_pdf(files / "a.pdf", ["text"])
    store = FakeStore({"k/a.pdf": pdf})

    result = loader_with(store, temp_root).load(make_request(None, [("03001", "k/a.pdf")]))

    assert result.sources[0].document_id == "03001"


def test_pdf_without_text_is_skipped_as_no_text(files, temp_root):
    pdf = make_pdf(files / "blank.pdf", ["", ""])
    store = FakeStore({"k/blank.pdf": pdf})

    result = loader_with(store, temp_root).load(make_request(BODY, [("3001", "k/blank.pdf")]))

    assert result.skipped == (SkippedDocument("3001", SkipReason.NO_TEXT),)


def test_broken_pdf_is_skipped_as_parse_failed(files, temp_root):
    broken = files / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7 this is not really a pdf")
    store = FakeStore({"k/broken.pdf": broken})

    result = loader_with(store, temp_root).load(make_request(BODY, [("3001", "k/broken.pdf")]))

    assert len(result.skipped) == 1
    assert result.skipped[0].reason is SkipReason.PARSE_FAILED
    assert result.skipped[0].error_type


@pytest.mark.parametrize("key", ["k/file.docx", "k/no-extension", "k/archive.zip"])
def test_unsupported_type_is_skipped_without_download(temp_root, key):
    store = FakeStore()

    result = loader_with(store, temp_root).load(make_request(BODY, [("3001", key)]))

    assert result.skipped == (SkippedDocument("3001", SkipReason.UNSUPPORTED_TYPE),)
    assert store.calls == []


def test_upper_case_extension_is_supported(files, temp_root):
    pdf = make_pdf(files / "a.pdf", ["text"])
    store = FakeStore({"k/A.PDF": pdf})

    result = loader_with(store, temp_root).load(make_request(None, [("3001", "k/A.PDF")]))

    assert [source.kind for source in result.sources] == [SourceKind.PDF]


def test_download_failure_skips_only_that_document_and_keeps_order(files, temp_root):
    first = make_pdf(files / "first.pdf", ["first"])
    third = make_pdf(files / "third.pdf", ["third"])
    store = FakeStore({"k/1.pdf": first, "k/2.pdf": client_error("404"), "k/3.pdf": third})

    result = loader_with(store, temp_root).load(
        make_request(None, [("1", "k/1.pdf"), ("2", "k/2.pdf"), ("3", "k/3.pdf")])
    )

    assert [source.document_id for source in result.sources] == ["1", "3"]
    assert result.skipped == (SkippedDocument("2", SkipReason.DOWNLOAD_FAILED, "404"),)
    assert [key for key, _ in store.calls] == ["k/1.pdf", "k/2.pdf", "k/3.pdf"]


def test_missing_bucket_skips_every_attachment_and_warns_once(temp_root, caplog):
    def store_factory():
        raise StorageNotConfiguredError("S3_BUCKET_NAME이 설정되지 않았습니다")

    loader = SourceLoader(store_factory, temp_root=temp_root)
    with caplog.at_level(logging.WARNING):
        result = loader.load(make_request(BODY, [("1", "k/1.pdf"), ("2", "k/2.hwp")]))

    assert [item.reason for item in result.skipped] == [SkipReason.STORAGE_NOT_CONFIGURED] * 2
    assert [source.kind for source in result.sources] == [SourceKind.BODY]
    assert sum("S3_BUCKET_NAME이 설정되지 않아" in record.message for record in caplog.records) == 1


class FlakyFactory:
    """처음 failures번은 예외를 내고, 그 뒤로는 저장소를 돌려준다."""

    def __init__(self, store: FakeStore, failures: int) -> None:
        self.store = store
        self.failures = failures
        self.calls = 0

    def __call__(self) -> FakeStore:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("client 생성 실패 secret-endpoint-value")
        return self.store


def test_store_error_skips_attachments_keeps_body_and_logs_only_error_type(
    files, temp_root, caplog
):
    pdf = make_pdf(files / "a.pdf", ["text"])
    factory = FlakyFactory(FakeStore({"k/1.pdf": pdf}), failures=1)
    loader = SourceLoader(factory, temp_root=temp_root)

    with caplog.at_level(logging.INFO):
        result = loader.load(
            make_request(BODY, [("0", "k/0.docx"), ("1", "k/1.pdf"), ("2", "k/2.hwp")])
        )

    assert [source.kind for source in result.sources] == [SourceKind.BODY]
    assert result.skipped == (
        SkippedDocument("0", SkipReason.UNSUPPORTED_TYPE),
        SkippedDocument("1", SkipReason.STORAGE_UNAVAILABLE, "RuntimeError"),
        SkippedDocument("2", SkipReason.STORAGE_UNAVAILABLE, "RuntimeError"),
    )
    log = "\n".join(record.getMessage() for record in caplog.records)
    assert "errorType=RuntimeError" in log
    assert "secret-endpoint-value" not in log
    assert list(temp_root.iterdir()) == []


def test_store_error_is_not_retried_within_the_same_request(files, temp_root):
    factory = FlakyFactory(FakeStore(), failures=10)
    loader = SourceLoader(factory, temp_root=temp_root)

    loader.load(make_request(None, [("1", "k/1.pdf"), ("2", "k/2.pdf"), ("3", "k/3.hwp")]))

    assert factory.calls == 1


def test_store_error_is_retried_on_the_next_request(files, temp_root):
    pdf = make_pdf(files / "a.pdf", ["text"])
    store = FakeStore({"k/1.pdf": pdf})
    factory = FlakyFactory(store, failures=1)
    loader = SourceLoader(factory, temp_root=temp_root)
    request = make_request(None, [("1", "k/1.pdf")])

    first = loader.load(request)
    second = loader.load(request)

    assert first.skipped == (SkippedDocument("1", SkipReason.STORAGE_UNAVAILABLE, "RuntimeError"),)
    assert [source.document_id for source in second.sources] == ["1"]
    assert second.skipped == ()
    assert factory.calls == 2


def test_time_budget_exceeded_skips_remaining_attachments_without_download(files, temp_root):
    clock = FakeClock()
    pdf = make_pdf(files / "a.pdf", ["text"])
    # 첫 다운로드가 31초 걸린 것으로 만든다
    store = FakeStore(
        {"k/1.pdf": pdf, "k/2.pdf": pdf, "k/3.hwp": pdf},
        on_download=lambda key: clock.advance(31),
    )
    loader = loader_with(store, temp_root, time_budget_seconds=30, clock=clock)

    result = loader.load(make_request(BODY, [("1", "k/1.pdf"), ("2", "k/2.pdf"), ("3", "k/3.hwp")]))

    assert [source.document_id for source in result.sources] == [None, "1"]
    assert result.skipped == (
        SkippedDocument("2", SkipReason.TIME_BUDGET_EXCEEDED),
        SkippedDocument("3", SkipReason.TIME_BUDGET_EXCEEDED),
    )
    assert [key for key, _ in store.calls] == ["k/1.pdf"]


# ---------- HWP·HWPX ----------


def test_hwpx_becomes_one_source_without_page_number(files, temp_root):
    hwpx = make_hwpx(files / "a.hwpx", ["지원 자격", "직전 학기 평점 3.5 이상"])
    store = FakeStore({"k/a.hwpx": hwpx})

    result = loader_with(store, temp_root).load(make_request(None, [("3001", "k/a.hwpx")]))

    assert len(result.sources) == 1
    source = result.sources[0]
    assert source.kind is SourceKind.HWPX
    assert source.pages == (SourcePage(None, "지원 자격\n직전 학기 평점 3.5 이상"),)


def test_hwp_success_and_failure(files, temp_root, monkeypatch):
    dummy = files / "dummy.hwp"
    dummy.write_bytes(b"not used by the fake extractor")
    store = FakeStore({"k/ok.hwp": dummy, "k/bad.hwp": dummy})

    def fake_extract(path: str):
        if path.endswith("0.hwp"):
            return "한글 공고 본문", None
        return "", "텍스트 추출 중 오류: fake"

    monkeypatch.setattr(parser_module, "extract_text_from_hwp", fake_extract)

    result = loader_with(store, temp_root).load(
        make_request(None, [("1", "k/ok.hwp"), ("2", "k/bad.hwp")])
    )

    assert [(s.document_id, s.kind, s.pages) for s in result.sources] == [
        ("1", SourceKind.HWP, (SourcePage(None, "한글 공고 본문"),))
    ]
    assert result.skipped == (SkippedDocument("2", SkipReason.PARSE_FAILED, "ValueError"),)


# ---------- 임시 폴더·로그 ----------


class _Escape(BaseException):
    """except Exception에 잡히지 않고 load 밖으로 나가는 예외."""


def test_temp_files_are_removed_after_success_parse_failure_and_escape(files, temp_root):
    pdf = make_pdf(files / "a.pdf", ["text"])
    store = FakeStore({"k/a.pdf": pdf})
    request = make_request(None, [("1", "k/a.pdf")])

    loader_with(store, temp_root).load(request)
    assert list(temp_root.iterdir()) == []

    def parse_fails(path):
        raise RuntimeError("파서 오류")

    loader_with(store, temp_root, parse_pages=parse_fails).load(request)
    assert list(temp_root.iterdir()) == []

    def parse_escapes(path):
        raise _Escape()

    with pytest.raises(_Escape):
        loader_with(store, temp_root, parse_pages=parse_escapes).load(request)
    assert list(temp_root.iterdir()) == []


def test_download_path_does_not_contain_object_key(files, temp_root):
    pdf = make_pdf(files / "a.pdf", ["text"])
    store = FakeStore({SECRET_KEY: pdf})

    loader_with(store, temp_root).load(make_request(None, [("1", SECRET_KEY)]))

    _, destination = store.calls[0]
    assert destination.name == "0.pdf"
    assert "secret-path" not in str(destination)
    assert "abc123" not in str(destination)


def test_logs_have_counts_and_timings_but_no_text_or_object_key(files, temp_root, caplog):
    pdf = make_pdf(files / "a.pdf", ["Page one secret words", "Page two"])
    store = FakeStore({SECRET_KEY: pdf, "k/missing.pdf": client_error("AccessDenied")})

    with caplog.at_level(logging.INFO):
        loader_with(store, temp_root).load(
            make_request(BODY, [("3001", SECRET_KEY), ("3002", "k/missing.pdf")])
        )

    log = "\n".join(record.getMessage() for record in caplog.records)
    assert f"type=BODY pages=- chars={len(BODY)}" in log
    assert "documentId=3001 type=PDF pages=2 chars=" in log
    assert "downloadSeconds=" in log and "parseSeconds=" in log
    assert "documentId=3002 reason=DOWNLOAD_FAILED errorType=AccessDenied" in log
    assert "입력 준비 완료 scholarshipId=1001 version=2 sources=2 skipped=1" in log
    assert "totalSeconds=" in log
    assert "secret" not in log
    assert "지원 자격" not in log
    assert "k/missing.pdf" not in log


# ---------- 게시일과 제목: 신청 기간의 연도를 정할 때만 쓰는 참고 값 ----------

SOURCES_LOGGER = "src.service.modules.document_analysis.sources"


def request_with(**fields) -> DocumentAnalysisRequest:
    return DocumentAnalysisRequest.model_validate(
        {"scholarshipId": "1001", "scholarshipVersion": 2, "sourceText": BODY, "documents": []}
        | fields
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-11-20", date(2026, 11, 20)),
        (" 2026-11-20 ", date(2026, 11, 20)),
        ("2028-02-29", date(2028, 2, 29)),
    ],
)
def test_published_date_is_passed_to_the_analysis_input_as_a_date(
    temp_root, caplog, value, expected
):
    with caplog.at_level(logging.WARNING, logger=SOURCES_LOGGER):
        result = loader_with(FakeStore(), temp_root).load(request_with(publishedDate=value))

    assert result.published_date == expected
    assert caplog.records == []


@pytest.mark.parametrize(
    "value",
    ["2026/11/20", "2026.11.20", "20261120", "2026-02-30", "2026-11-20T09:00:00", "", "어제"],
)
def test_published_date_in_another_form_is_ignored_with_a_warning(temp_root, caplog, value):
    with caplog.at_level(logging.WARNING, logger=SOURCES_LOGGER):
        result = loader_with(FakeStore(), temp_root).load(request_with(publishedDate=value))

    # 게시일은 참고 값이다. 형식이 틀려도 본문은 그대로 읽는다.
    assert result.published_date is None
    assert [source.kind for source in result.sources] == [SourceKind.BODY]
    (record,) = caplog.records
    assert "publishedDate 형식 오류" in record.getMessage()
    assert "scholarshipId=1001 version=2" in record.getMessage()


@pytest.mark.parametrize("fields", [{}, {"publishedDate": None, "title": None}])
def test_missing_published_date_and_title_are_none_without_a_warning(temp_root, caplog, fields):
    with caplog.at_level(logging.WARNING, logger=SOURCES_LOGGER):
        result = loader_with(FakeStore(), temp_root).load(request_with(**fields))

    assert (result.published_date, result.title) == (None, None)
    assert caplog.records == []


def test_non_text_published_date_and_title_do_not_reject_the_request(temp_root):
    request = request_with(publishedDate=20261120, title=["2026년 장학생 선발"])

    result = loader_with(FakeStore(), temp_root).load(request)

    assert (result.published_date, result.title) == (None, None)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026년 2학기 장학생 선발", "2026년 2학기 장학생 선발"),
        ("  장학 공고\n", "장학 공고"),
        ("   ", None),
    ],
)
def test_title_is_passed_trimmed_and_a_blank_title_is_none(temp_root, value, expected):
    result = loader_with(FakeStore(), temp_root).load(request_with(title=value))

    assert result.title == expected


def test_title_and_published_date_are_not_logged(temp_root, caplog):
    secret_title = "제목-표식-51ab7e"

    with caplog.at_level(logging.DEBUG):
        loader_with(FakeStore(), temp_root).load(
            request_with(title=secret_title, publishedDate="2026/11/20")
        )

    assert "publishedDate 형식 오류" in caplog.text
    assert secret_title not in caplog.text
    assert "2026/11/20" not in caplog.text
