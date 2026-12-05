"""S3 저장소가 키를 직접 넘기지 않고, 설정한 버킷으로 받는지 확인한다. boto3는 가짜로 바꾼다."""

from pathlib import Path

import pytest

from src.service.modules.document import repository as repository_module
from src.service.modules.document.repository import (
    S3_CLIENT_CONFIG,
    DocumentRepository,
    StorageNotConfiguredError,
)


class FakeS3Client:
    def __init__(self) -> None:
        self.downloads: list[tuple[str, str, str]] = []

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        self.downloads.append((bucket, key, filename))


@pytest.fixture
def boto3_calls(monkeypatch):
    calls: list[tuple[tuple, dict]] = []
    client = FakeS3Client()

    def fake_client(*args, **kwargs):
        calls.append((args, kwargs))
        return client

    monkeypatch.setattr(repository_module.boto3, "client", fake_client)
    return calls, client


def test_client_is_created_without_access_keys(boto3_calls):
    calls, _ = boto3_calls

    DocumentRepository(bucket="test-bucket", region="ap-northeast-2")

    assert calls == [(("s3",), {"region_name": "ap-northeast-2", "config": S3_CLIENT_CONFIG})]
    args, kwargs = calls[0]
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs


def test_client_config_has_short_timeouts():
    assert S3_CLIENT_CONFIG.connect_timeout == 3
    assert S3_CLIENT_CONFIG.read_timeout == 10
    assert S3_CLIENT_CONFIG.retries == {"max_attempts": 2}


def test_download_uses_configured_bucket_and_key(boto3_calls, tmp_path: Path):
    _, client = boto3_calls
    repository = DocumentRepository(bucket="test-bucket", region="ap-northeast-2")
    destination = tmp_path / "nested" / "0.pdf"

    result = repository.download_file("prefix/fake-key.pdf", destination)

    assert result == destination
    assert destination.parent.is_dir()
    assert client.downloads == [("test-bucket", "prefix/fake-key.pdf", str(destination))]


@pytest.mark.parametrize("bucket", [None, ""])
def test_missing_bucket_raises_before_creating_client(boto3_calls, bucket):
    calls, _ = boto3_calls

    with pytest.raises(StorageNotConfiguredError):
        DocumentRepository(bucket=bucket, region="ap-northeast-2")

    assert calls == []
