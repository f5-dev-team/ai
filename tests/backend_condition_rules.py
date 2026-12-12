"""Backend가 condition-analyses 응답을 받는지 확인하는 규칙.

Backend ConditionRag.enrich의 응답 검사를 순서대로 옮긴 것이다(backend develop 7e03555).
Backend는 하나라도 어기면 그 공고의 응답 전체를 버리고 조건을 의견 없이 둔다. 그래서 어긴 규칙의
이름 하나만 돌려준다.

Backend의 JSON 읽기 규칙도 같이 본다: 모르는 키를 거부하고, 타입을 자동으로 바꾸지 않는다.
"""

from typing import Any

from src.service.modules.document_analysis.sources import normalize_whitespace

STATUSES = {"MET", "NOT_MET", "NEEDS_REVIEW"}
REPLY_KEYS = {"scholarshipId", "scholarshipVersion", "results"}
RESULT_KEYS = {"conditionId", "status", "reason", "evidence"}
CITATION_KEYS = {"quote", "sourceLocation"}
LOCATION_KEYS = {"documentId", "page", "section"}


def _is_int(value: object) -> bool:
    return type(value) is int


def backend_rejection(
    request: dict[str, Any],
    reply: Any,
    *,
    body: str = "",
    document_ids: frozenset[str] | set[str] = frozenset(),
) -> str | None:
    """Backend가 응답을 버리는 이유. 받으면 None.

    request는 Backend가 보낸 요청 JSON, reply는 AI의 200 응답 JSON이다.
    body는 Backend가 대조에 쓰는 본문(공백을 정리한 한 줄), document_ids는 그 버전의 첨부 id다.
    """
    if not isinstance(reply, dict) or set(reply) - REPLY_KEYS:
        return "응답의 모양"
    if type(reply.get("scholarshipId")) is not str or not _is_int(reply.get("scholarshipVersion")):
        return "scholarshipId·scholarshipVersion의 타입"
    if reply["scholarshipId"] != request["scholarshipId"]:
        return "scholarshipId"
    if reply["scholarshipVersion"] != request["scholarshipVersion"]:
        return "scholarshipVersion"
    results = reply.get("results")
    if not isinstance(results, list) or len(results) != len(request["conditions"]):
        return "results의 개수"

    expected = {condition["conditionId"] for condition in request["conditions"]}
    for result in results:
        if not isinstance(result, dict) or set(result) - RESULT_KEYS:
            return "result의 모양"
        condition_id = result.get("conditionId")
        if type(condition_id) is not str or condition_id not in expected:
            return "conditionId"
        expected.remove(condition_id)
        if result.get("status") not in STATUSES:
            return "status"
        reason = result.get("reason")
        if type(reason) is not str or not reason.strip():
            return "reason"
        evidence = result.get("evidence")
        if not isinstance(evidence, list):
            return "evidence"
        if not evidence and result["status"] != "NEEDS_REVIEW":
            return "evidence 없는 판정"
        for citation in evidence:
            if not isinstance(citation, dict) or set(citation) - CITATION_KEYS:
                return "evidence의 모양"
            location = citation.get("sourceLocation")
            if not isinstance(location, dict) or set(location) - LOCATION_KEYS:
                return "sourceLocation"
            quote = citation.get("quote")
            if type(quote) is not str:
                return "quote"
            page = location.get("page")
            if page is not None and (not _is_int(page) or page < 1):
                return "page"
            section = location.get("section")
            if section is not None and type(section) is not str:
                return "section"
            normalized = normalize_whitespace(quote)
            if not normalized:
                return "빈 quote"
            document_id = location.get("documentId")
            if document_id is None:
                if normalized not in body:
                    return "본문에 없는 quote"
            elif type(document_id) is not str or document_id not in document_ids:
                return "연결되지 않은 documentId"
    return None
