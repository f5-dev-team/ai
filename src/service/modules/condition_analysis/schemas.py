"""condition-analyses 요청·응답 스키마.

Backend(f5-dev-team/backend)의 ConditionRag가 보내는 요청과 읽는 응답에 형식을 맞춘다.
Backend는 응답에서 규칙을 하나라도 어기면 그 공고의 응답 전체를 버린다(조건 하나만 버리지 않는다).
그래서 응답 모델이 같은 규칙을 먼저 검사한다. 어긴 응답은 만들어지지 않는다.

- 요청한 조건마다 결과가 정확히 하나다(이 검사는 service.py가 한다).
- reason은 비어 있지 않다.
- evidence가 비어 있으면 status는 NEEDS_REVIEW다.
- 근거의 인용문은 공백을 정리한 뒤에도 비어 있지 않고, page는 없거나 1 이상이다.
"""

from enum import StrEnum
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)
from pydantic.alias_generators import to_camel

from src.service.modules.document_analysis.schemas import SourceLocation
from src.service.modules.document_analysis.sources import normalize_whitespace


class ConditionStatus(StrEnum):
    MET = "MET"
    NOT_MET = "NOT_MET"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class _RequestModel(BaseModel):
    """Backend가 보내는 값. 모르는 필드는 무시한다."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")


class _ResponseModel(BaseModel):
    """AI가 돌려주는 값. 계약에 없는 필드는 거부한다."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class ConditionInput(_RequestModel):
    condition_id: StrictStr = Field(min_length=1)
    field: str
    # 관리자가 고친 조건은 설명이나 인용문이 비어 있을 수 있다. 없다고 요청을 거부하지 않는다.
    description: str | None = None
    source_quote: str | None = None

    @field_validator("description", "source_quote", mode="before")
    @classmethod
    def _ignore_non_text(cls, value: object) -> object:
        return value if isinstance(value, str) else None


class ConditionAnalysisRequest(_RequestModel):
    scholarship_id: StrictStr = Field(min_length=1)
    scholarship_version: StrictInt
    # 조건과 관련된 학생 정보만 온다. 관련된 정보가 없으면 빈 객체다.
    student_profile: dict[str, Any] = Field(default_factory=dict)
    conditions: list[ConditionInput]

    @field_validator("student_profile", mode="before")
    @classmethod
    def _missing_profile_is_empty(cls, value: object) -> object:
        return {} if value is None else value

    @model_validator(mode="after")
    def _condition_ids_are_unique(self) -> "ConditionAnalysisRequest":
        ids = [condition.condition_id for condition in self.conditions]
        if len(set(ids)) != len(ids):
            # 같은 id가 두 번 오면 "조건마다 결과 하나"를 지킬 수 없다.
            raise ValueError("conditionId가 중복됩니다")
        return self


class Evidence(_ResponseModel):
    # 공고 원문(본문 또는 첨부)에 글자 그대로 있는 구절
    quote: str
    # 본문이면 documentId가 None이다. Backend는 sourceLocation이 없는 근거를 받지 않는다.
    source_location: SourceLocation

    @field_validator("quote")
    @classmethod
    def _quote_is_not_blank(cls, value: str) -> str:
        if not normalize_whitespace(value):
            raise ValueError("quote가 비어 있습니다")
        return value

    @model_validator(mode="after")
    def _page_starts_at_one(self) -> "Evidence":
        page = self.source_location.page
        if page is not None and page < 1:
            raise ValueError("page는 1 이상이어야 합니다")
        return self


class ConditionResult(_ResponseModel):
    condition_id: str
    status: ConditionStatus
    reason: str
    evidence: list[Evidence]

    @field_validator("reason")
    @classmethod
    def _reason_is_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reason이 비어 있습니다")
        return value

    @model_validator(mode="after")
    def _no_verdict_without_evidence(self) -> "ConditionResult":
        if not self.evidence and self.status is not ConditionStatus.NEEDS_REVIEW:
            raise ValueError("evidence가 없으면 status는 NEEDS_REVIEW여야 합니다")
        return self


class ConditionAnalysisResponse(_ResponseModel):
    scholarship_id: str
    scholarship_version: StrictInt
    results: list[ConditionResult]
