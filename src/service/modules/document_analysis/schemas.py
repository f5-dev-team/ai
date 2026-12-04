"""document-analyses 요청·응답 스키마.

Backend(f5-dev-team/backend)의 DocumentAnalysisRequest, DocumentAnalysisResult와 형식을 맞춘다.
Backend는 계약에 없는 필드나 타입이 다른 값이 하나라도 있으면 응답 전체를 버린다.
그래서 응답 모델은 모르는 필드를 거부하고, 값의 타입을 자동으로 바꾸지 않는다.
"""

from enum import StrEnum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)
from pydantic.alias_generators import to_camel

ANALYSIS_ID_PATTERN = r"^[a-zA-Z0-9_-]{1,128}$"


class ProcessingStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class _RequestModel(BaseModel):
    """Backend가 보내는 값. 모르는 필드는 무시한다."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")


class _ResponseModel(BaseModel):
    """AI가 돌려주는 값. 계약에 없는 필드는 거부한다."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class AnalysisDocument(_RequestModel):
    document_id: str
    object_key: str


class DocumentAnalysisRequest(_RequestModel):
    scholarship_id: str
    scholarship_version: StrictInt
    source_text: str | None = None
    documents: list[AnalysisDocument]

    @model_validator(mode="after")
    def _require_text_or_documents(self) -> "DocumentAnalysisRequest":
        has_text = self.source_text is not None and self.source_text.strip() != ""
        if not has_text and not self.documents:
            raise ValueError("sourceText와 documents가 모두 비어 있습니다")
        return self


# expectedValue는 받은 값을 바꾸지 않고 그대로 내보낸다. 3과 3.0과 "3"은 서로 다른 값이다.
Scalar = StrictInt | StrictFloat | StrictStr


class SourceLocation(_ResponseModel):
    document_id: str | None = None
    page: StrictInt | None = None
    section: str | None = None


class Requirement(_ResponseModel):
    field: str
    operator: str
    expected_value: Scalar | list[Scalar] | None = None
    gpa_scale: StrictInt | StrictFloat | None = None
    required: StrictBool
    description: str
    source_quote: str | None = None
    source_location: SourceLocation | None = None


class DocumentAnalysisAccepted(_ResponseModel):
    """POST 202 응답."""

    analysis_id: str = Field(pattern=ANALYSIS_ID_PATTERN)
    processing_status: ProcessingStatus


class DocumentAnalysisResult(_ResponseModel):
    """GET 200 응답. 진행 중이거나 FAILED이면 아래 두 값은 null이다."""

    analysis_id: str = Field(pattern=ANALYSIS_ID_PATTERN)
    scholarship_id: str
    scholarship_version: StrictInt
    processing_status: ProcessingStatus
    requirements_complete: StrictBool | None = None
    requirements: list[Requirement] | None = None
