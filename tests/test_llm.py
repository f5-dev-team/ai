"""LLM 클라이언트: 요청 인자, 응답·오류 분류, 제공자 선택. 실제 API는 부르지 않는다."""

from types import SimpleNamespace

import httpx2
import openai
import pytest

from src.service.modules.document_analysis import llm
from src.service.modules.document_analysis.llm import (
    LlmCallError,
    LlmErrorKind,
    MockLlmClient,
    OpenAiClient,
    UnavailableLlmClient,
    build_llm_client,
    resolve_provider,
)

SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
REQUEST = httpx2.Request("POST", "https://api.invalid/v1/chat/completions")
SECRET_TEXT = "공고 본문 비밀 문장"


def completion(
    content: str | None = '{"conditions": []}',
    *,
    finish_reason: str = "stop",
    refusal: str | None = None,
    usage: object | None = SimpleNamespace(prompt_tokens=120, completion_tokens=30),
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    return SimpleNamespace(choices=[choice], usage=usage)


class FakeSdk:
    """openai.OpenAI 자리에 넣는 가짜. create() 호출 인자를 기록한다."""

    def __init__(self, result: object) -> None:
        self.calls: list[dict] = []
        self._result = result
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def client_with(result: object) -> tuple[OpenAiClient, FakeSdk]:
    sdk = FakeSdk(result)
    return OpenAiClient("gpt-test", "none", sdk_factory=lambda: sdk), sdk


def call(client) -> object:
    return client.complete(
        system="규칙", user="공고", schema_name="conditions", json_schema=SCHEMA, timeout=12.5
    )


def status_error(cls: type, status: int) -> Exception:
    response = httpx2.Response(status, request=REQUEST)
    return cls(SECRET_TEXT, response=response, body=None)


def test_request_uses_strict_json_schema_and_given_settings():
    client, sdk = client_with(completion())

    call(client)

    assert sdk.calls == [
        {
            "model": "gpt-test",
            "messages": [
                {"role": "system", "content": "규칙"},
                {"role": "user", "content": "공고"},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "conditions", "strict": True, "schema": SCHEMA},
            },
            "reasoning_effort": "none",
            "timeout": 12.5,
        }
    ]


def test_response_text_and_token_counts_are_returned():
    client, _ = client_with(completion('{"conditions": [1]}'))

    response = call(client)

    assert (response.text, response.input_tokens, response.output_tokens) == (
        '{"conditions": [1]}',
        120,
        30,
    )


def test_missing_usage_counts_as_zero_tokens():
    client, _ = client_with(completion(usage=None))

    response = call(client)

    assert (response.input_tokens, response.output_tokens) == (0, 0)


def test_sdk_is_created_once_on_first_call():
    created: list[FakeSdk] = []

    def factory() -> FakeSdk:
        created.append(FakeSdk(completion()))
        return created[-1]

    client = OpenAiClient("gpt-test", "none", sdk_factory=factory)
    assert created == []

    call(client)
    call(client)

    assert len(created) == 1
    assert len(created[0].calls) == 2


def test_sdk_own_retry_is_turned_off(monkeypatch):
    received: list[dict] = []

    def fake_openai(**kwargs):
        received.append(kwargs)
        return object()

    monkeypatch.setattr(openai, "OpenAI", fake_openai)

    llm._create_openai_sdk()

    # 키를 코드로 넘기지 않고(SDK가 환경변수에서 읽음) SDK 재시도는 끈다.
    assert received == [{"max_retries": 0}]


@pytest.mark.parametrize(
    ("result", "kind"),
    [
        pytest.param(completion(finish_reason="length"), LlmErrorKind.TRUNCATED, id="length"),
        pytest.param(completion(refusal="거부"), LlmErrorKind.REFUSAL, id="refusal"),
        pytest.param(
            completion(finish_reason="content_filter"), LlmErrorKind.REFUSAL, id="content_filter"
        ),
        pytest.param(completion(None), LlmErrorKind.BAD_RESPONSE, id="content None"),
        pytest.param(completion("  "), LlmErrorKind.BAD_RESPONSE, id="content blank"),
        pytest.param(
            SimpleNamespace(choices=[], usage=None), LlmErrorKind.BAD_RESPONSE, id="no choices"
        ),
    ],
)
def test_unusable_response_raises_call_error(result, kind):
    client, _ = client_with(result)

    with pytest.raises(LlmCallError) as raised:
        call(client)

    assert raised.value.kind is kind
    assert raised.value.retryable is False


@pytest.mark.parametrize(
    ("error", "kind", "status", "retryable"),
    [
        pytest.param(
            openai.APITimeoutError(REQUEST), LlmErrorKind.TIMEOUT, None, False, id="timeout"
        ),
        pytest.param(
            openai.APIConnectionError(message=SECRET_TEXT, request=REQUEST),
            LlmErrorKind.CONNECTION,
            None,
            True,
            id="connection",
        ),
        pytest.param(
            status_error(openai.RateLimitError, 429),
            LlmErrorKind.RATE_LIMIT,
            429,
            True,
            id="429",
        ),
        pytest.param(
            status_error(openai.InternalServerError, 500), LlmErrorKind.SERVER, 500, True, id="500"
        ),
        pytest.param(
            status_error(openai.InternalServerError, 503), LlmErrorKind.SERVER, 503, True, id="503"
        ),
        pytest.param(
            status_error(openai.BadRequestError, 400),
            LlmErrorKind.BAD_REQUEST,
            400,
            False,
            id="400",
        ),
        pytest.param(
            status_error(openai.AuthenticationError, 401),
            LlmErrorKind.BAD_REQUEST,
            401,
            False,
            id="401",
        ),
        pytest.param(
            status_error(openai.NotFoundError, 404), LlmErrorKind.BAD_REQUEST, 404, False, id="404"
        ),
        pytest.param(RuntimeError(SECRET_TEXT), LlmErrorKind.UNEXPECTED, None, False, id="other"),
    ],
)
def test_sdk_error_is_classified(error, kind, status, retryable):
    client, _ = client_with(error)

    with pytest.raises(LlmCallError) as raised:
        call(client)

    assert raised.value.kind is kind
    assert raised.value.status == status
    assert raised.value.retryable is retryable
    assert raised.value.error_type == type(error).__name__


def test_call_error_does_not_carry_the_sdk_message():
    client, _ = client_with(status_error(openai.BadRequestError, 400))

    with pytest.raises(LlmCallError) as raised:
        call(client)

    error = raised.value
    assert SECRET_TEXT not in str(error)
    assert SECRET_TEXT not in repr(error)
    # from None: 원래 예외(메시지 포함)가 traceback에 이어 붙지 않는다.
    assert error.__cause__ is None
    assert error.__suppress_context__ is True


def test_missing_key_fails_at_first_call_not_at_construction():
    def factory():
        raise openai.OpenAIError("The api_key client option must be set")

    client = OpenAiClient("gpt-test", "none", sdk_factory=factory)  # 여기서는 실패하지 않는다

    with pytest.raises(LlmCallError) as raised:
        call(client)

    assert raised.value.kind is LlmErrorKind.NOT_CONFIGURED
    assert raised.value.retryable is False


def test_mock_client_returns_no_conditions():
    response = call(MockLlmClient())

    assert (response.text, response.input_tokens, response.output_tokens) == (
        '{"conditions": []}',
        0,
        0,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "openai"),
        ("", "openai"),
        ("  ", "openai"),
        ("openai", "openai"),
        (" OpenAI ", "openai"),
        ("mock", "mock"),
        ("MOCK", "mock"),
        ("gemini", "gemini"),
    ],
)
def test_resolve_provider(value, expected):
    assert resolve_provider(value) == expected


@pytest.mark.parametrize(
    ("provider", "expected_type"),
    [
        (None, OpenAiClient),
        ("openai", OpenAiClient),
        ("mock", MockLlmClient),
        ("gemini", UnavailableLlmClient),
    ],
)
def test_build_llm_client_selects_by_provider(provider, expected_type):
    client = build_llm_client(provider, "gpt-test", "low")

    assert type(client) is expected_type
    if expected_type is OpenAiClient:
        assert (client.model, client.reasoning_effort) == ("gpt-test", "low")


def test_unknown_provider_fails_when_called():
    with pytest.raises(LlmCallError) as raised:
        call(build_llm_client("gemini", "gpt-test", "none"))

    assert raised.value.kind is LlmErrorKind.NOT_CONFIGURED
