"""조건 추출 테스트용 가짜 LLM. 네트워크를 쓰지 않는다."""

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.service.modules.document_analysis.llm import LlmCallError, LlmErrorKind, LlmResponse


@dataclass(frozen=True)
class LlmCall:
    system: str
    user: str
    schema_name: str
    json_schema: dict[str, Any]
    timeout: float


def cond(
    quote: str,
    field: str = "other",
    operator: str = "TEXT",
    expected: object = None,
    *,
    scale: object = None,
    required: bool = True,
    description: str = "조건 설명",
) -> dict[str, object]:
    """LLM이 돌려주는 조건 하나(계약과 같은 camelCase 키)."""
    return {
        "sourceQuote": quote,
        "field": field,
        "operator": operator,
        "expectedValue": expected,
        "gpaScale": scale,
        "required": required,
        "description": description,
    }


def answer(conditions: list[object] | tuple[object, ...] = (), period_quote: object = None) -> str:
    """LLM 응답 원문(v4 모양). 조건 목록과 신청 기간 구절(applicationPeriodQuote)을 함께 담는다.

    FakeLlmClient에 조건 목록(list)만 주면 이 키가 없는 옛 모양의 응답이 나간다.
    """
    return json.dumps(
        {"conditions": list(conditions), "applicationPeriodQuote": period_quote},
        ensure_ascii=False,
    )


def llm_error(kind: LlmErrorKind, status: int | None = None) -> LlmCallError:
    return LlmCallError(kind, status=status, error_type="FakeError")


class FakeLlmClient:
    """정해 둔 결과를 차례로 돌려준다.

    결과 하나는 조건 목록(list), 응답 원문(str), 예외 중 하나다.
    - outcomes: 호출 순서대로 쓴다. 마지막 결과는 계속 되풀이한다.
    - by_marker: 사용자 메시지에 들어 있는 글자 → 그 조각 전용 결과 목록. outcomes보다 먼저 본다.
    정해 둔 결과가 없으면 조건 0개를 돌려준다.
    """

    model = "fake-model"
    reasoning_effort = "none"

    def __init__(
        self,
        outcomes: list[object] | None = None,
        *,
        by_marker: dict[str, list[object]] | None = None,
        on_call: Callable[[LlmCall], None] | None = None,
    ) -> None:
        self._outcomes = list(outcomes or [])
        self._by_marker = {marker: list(items) for marker, items in (by_marker or {}).items()}
        self._on_call = on_call
        self._lock = threading.Lock()
        self.calls: list[LlmCall] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any],
        timeout: float,
    ) -> LlmResponse:
        call = LlmCall(system, user, schema_name, json_schema, timeout)
        with self._lock:
            self.calls.append(call)
            outcome = self._next(user)
        if self._on_call is not None:
            self._on_call(call)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, str):
            text = outcome
        else:
            text = json.dumps({"conditions": outcome}, ensure_ascii=False)
        return LlmResponse(text=text, input_tokens=len(user), output_tokens=len(text))

    def _next(self, user: str) -> object:
        for marker, queue in self._by_marker.items():
            if marker in user:
                return self._take(queue)
        return self._take(self._outcomes)

    @staticmethod
    def _take(queue: list[object]) -> object:
        if not queue:
            return []
        return queue.pop(0) if len(queue) > 1 else queue[0]
