from pathlib import Path

import boto3
from botocore.config import Config

from src.common.config import AWS_REGION, S3_BUCKET_NAME

# 키를 직접 넘기지 않는다. boto3가 환경변수(로컬 .env) → 인스턴스 IAM Role 순서로
# 자격 증명을 찾는다. 시간 한도는 짧게 둔다. S3가 멈춰도 분석 마감(100초)에 걸리기 전에
# 그 문서만 실패로 끝내기 위해서다.
S3_CLIENT_CONFIG = Config(
    connect_timeout=3,
    read_timeout=10,
    retries={"max_attempts": 2},
)


class StorageNotConfiguredError(RuntimeError):
    """S3 버킷 이름(S3_BUCKET_NAME)이 설정되지 않았다."""


class DocumentRepository:
    def __init__(
            self,
            bucket: str | None = S3_BUCKET_NAME,
            region: str = AWS_REGION,
    ):
        if not bucket:
            raise StorageNotConfiguredError("S3_BUCKET_NAME이 설정되지 않았습니다")

        self.bucket = bucket
        self.s3 = boto3.client(
            "s3",
            region_name=region,
            config=S3_CLIENT_CONFIG,
        )

    def list_files(self) -> list[str]:
        response = self.s3.list_objects_v2(
            Bucket=self.bucket
        )

        return [
            item["Key"]
            for item in response.get("Contents", [])
        ]

    def download_file(
            self,
            key: str,
            destination: str | Path,
    ) -> Path:
        destination_path = Path(destination)

        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.s3.download_file(
            self.bucket,
            key,
            str(destination_path),
        )

        return destination_path
