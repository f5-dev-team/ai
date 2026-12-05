"""LLM 호출 클라이언트.

조건 추출기는 LlmClient 하나만 안다. 구현은 셋이다.
- OpenAiClient: OpenAI Chat Completions + 구조화 출력(JSON 스키마 strict)
- MockLlmClient: 네트워크 없이 "조건 0개"를 돌려준다
- UnavailableLlmClient: 설정이 틀렸을 때. 부르면 항상 실패한다

openai 패키지는 첫 호출 때 import한다. 서버 기동과 mock 경로에서는 불러오지 않는다.
API 키는 코드로 넘기지 않는다. SDK가 환경변수 OPENAI_API_KEY를 직접 읽는다.

오류는 LlmCallError(kind)로 바꿔 올린다. SDK 예외 메시지에는 요청 내용이 섞일 수 있어
메시지를 옮기지 않고 종류, HTTP 상태 코드, 예외 클래스 이름만 담는다.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

DEFAULT_PROVIDER = "openai"
MOCK_PROVIDER = "mock"

MOCK_RESPONSE_TEXT = '{"conditions": []}'


class LlmErrorKind(StrEnum):
    RATE_LIMIT = "rate_limit"
    SERVER = "server"
    CONNECTION = "connection"
    TIMEOUT = "timeout"
    # 출력이 길이 제한에 걸려 중간에 끊겼다(JSON이 완성되지 않음)
    TRUNCATED = "truncated"
    REFUSAL = "refusal"
    # 400·401·403·404 등 다시 불러도 같은 결과가 나오는 요청 오류
    BAD_REQUEST = "bad_request"
    BAD_RESPONSE = "bad_response"
    NOT_CONFIGURED = "not_configured"
    UNEXPECTED = "unexpected"


# 잠시 뒤 다시 부르면 성공할 수 있는 오류. 시간 초과는 넣지 않는다(다시 불러도 시간이 모자란다).
RETRYABLE_KINDS = frozenset({LlmErrorKind.RATE_LIMIT, LlmErrorKind.SERVER, LlmErrorKind.CONNECTION})


class LlmCallError(Exception):
    def __init__(
        self, kind: LlmErrorKind, *, status: int | None = None, error_type: str | None = None
    ) -> None:
        super().__init__(kind.value)
        self.kind = kind
        self.status = status
        self.error_type = error_type

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS


@dataclass(frozen=True)
class LlmResponse:
    text: str
    input_tokens: int
    output_tokens: int


class LlmClient(Protocol):
    # 로그에 남기는 이름. 키나 주소는 담지 않는다.
    model: str
    reasoning_effort: str

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any],
        timeout: float,
    ) -> LlmResponse:
        """한 번 호출한다. 재시도하지 않는다. 실패하면 LlmCallError."""
        ...


def _create_openai_sdk() -> Any:
    from openai import OpenAI

    # SDK 자체 재시도를 끈다. 재시도는 조건 추출기가 시간 예산 안에서 한 번만 한다.
    return OpenAI(max_retries=0)


class OpenAiClient:
    def __init__(
        self,
        model: str,
        reasoning_effort: str,
        sdk_factory: Callable[[], Any] = _create_openai_sdk,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._sdk_factory = sdk_factory
        self._sdk: Any = None
        # 출처별 호출이 여러 스레드에서 동시에 들어온다.
        self._lock = threading.Lock()

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any],
        timeout: float,
    ) -> LlmResponse:
        sdk = self._get_sdk()
        try:
            completion = sdk.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "strict": True, "schema": json_schema},
                },
                reasoning_effort=self.reasoning_effort,
                timeout=timeout,
            )
        except Exception as exc:
            raise _to_call_error(exc) from None
        return _to_response(completion)

    def _get_sdk(self) -> Any:
        with self._lock:
            if self._sdk is None:
                try:
                    self._sdk = self._sdk_factory()
                except Exception as exc:  # 키가 없으면 SDK가 생성 단계에서 예외를 낸다
                    raise LlmCallError(
                        LlmErrorKind.NOT_CONFIGURED, error_type=type(exc).__name__
                    ) from None
            return self._sdk


def _to_call_error(exc: Exception) -> LlmCallError:
    import openai

    error_type = type(exc).__name__
    # APITimeoutError는 APIConnectionError의 하위 클래스다.
    # 시간 초과를 먼저 가려야 연결 오류로 분류되어 재시도되는 일이 없다.
    if isinstance(exc, openai.APITimeoutError):
        return LlmCallError(LlmErrorKind.TIMEOUT, error_type=error_type)
    if isinstance(exc, openai.APIConnectionError):
        return LlmCallError(LlmErrorKind.CONNECTION, error_type=error_type)
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        if status == 429:
            kind = LlmErrorKind.RATE_LIMIT
        elif status >= 500:
            kind = LlmErrorKind.SERVER
        else:
            kind = LlmErrorKind.BAD_REQUEST
        return LlmCallError(kind, status=status, error_type=error_type)
    return LlmCallError(LlmErrorKind.UNEXPECTED, error_type=error_type)


def _to_response(completion: Any) -> LlmResponse:
    choices = getattr(completion, "choices", None)
    if not choices:
        raise LlmCallError(LlmErrorKind.BAD_RESPONSE)
    choice = choices[0]
    if choice.finish_reason == "length":
        raise LlmCallError(LlmErrorKind.TRUNCATED)
    message = choice.message
    if choice.finish_reason == "content_filter" or getattr(message, "refusal", None):
        raise LlmCallError(LlmErrorKind.REFUSAL)
    text = message.content
    if not isinstance(text, str) or not text.strip():
        raise LlmCallError(LlmErrorKind.BAD_RESPONSE)
    usage = getattr(completion, "usage", None)
    return LlmResponse(
        text=text,
        input_tokens=getattr(usage, "prompt_tokens", None) or 0,
        output_tokens=getattr(usage, "completion_tokens", None) or 0,
    )


class MockLlmClient:
    """네트워크 없이 "조건 0개"를 돌려준다. 테스트와 키 없는 로컬 기동용."""

    model = "mock"
    reasoning_effort = "-"

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any],
        timeout: float,
    ) -> LlmResponse:
        return LlmResponse(text=MOCK_RESPONSE_TEXT, input_tokens=0, output_tokens=0)


class UnavailableLlmClient:
    """LLM_PROVIDER 값을 알 수 없을 때. 부르면 항상 실패해 분석이 FAILED로 드러난다."""

    model = "-"
    reasoning_effort = "-"

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any],
        timeout: float,
    ) -> LlmResponse:
        raise LlmCallError(LlmErrorKind.NOT_CONFIGURED)


def resolve_provider(value: str | None) -> str:
    """LLM_PROVIDER 값을 소문자로 정리한다. 없거나 비어 있으면 openai."""
    provider = (value or "").strip().lower()
    return provider or DEFAULT_PROVIDER


def build_llm_client(provider: str | None, model: str, reasoning_effort: str) -> LlmClient:
    resolved = resolve_provider(provider)
    if resolved == MOCK_PROVIDER:
        return MockLlmClient()
    if resolved == DEFAULT_PROVIDER:
        return OpenAiClient(model=model, reasoning_effort=reasoning_effort)
    return UnavailableLlmClient()
