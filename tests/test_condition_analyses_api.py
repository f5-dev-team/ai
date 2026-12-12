"""POST /api/ai/condition-analyses 가 Backend 계약대로 응답하는지 확인한다.

클라이언트는 Backend처럼 리다이렉트를 따라가지 않는다(follow_redirects=False).
모든 200 응답은 Backend의 응답 검사(tests/backend_condition_rules.py)를 통과해야 한다.
"""

import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.service.main import create_app
from src.service.modules.condition_analysis.schemas import (
    ConditionAnalysisRequest,
    ConditionInput,
    ConditionResult,
    ConditionStatus,
    Evidence,
)
from src.service.modules.condition_analysis.service import (
    NO_EVIDENCE_REASON,
    ConditionAnalyzer,
)
from src.service.modules.document_analysis.schemas import SourceLocation
from tests.backend_condition_rules import backend_rejection
from tests.contract_json import assert_same_json

URL = "/api/ai/condition-analyses"
BODY = "지원 자격: 학과장이 추천한 자. 학자금 지원구간 4구간 이하 또는 차상위계층."
DOCUMENT_IDS = frozenset({"731"})


def make_request(**changes: object) -> dict:
    request = {
        "scholarshipId": "1024",
        "scholarshipVersion": 3,
        "studentProfile": {"specialEligibility": "NONE"},
        "conditions": [
            {
                "conditionId": "58211",
                "field": "other",
                "description": "학자금 지원구간 4구간 이하이거나 차상위계층",
                "sourceQuote": "학자금 지원구간 4구간 이하 또는 차상위계층",
            },
            {
                "conditionId": "58212",
                "field": "other",
                "description": "학과장의 추천을 받은 사람",
                "sourceQuote": "학과장이 추천한 자",
            },
        ],
    }
    request.update(changes)
    return request


class FakeIndex:
    def __init__(self, *keys: tuple[str, int]) -> None:
        self._keys = set(keys)

    def has(self, scholarship_id: str, scholarship_version: int) -> bool:
        return (scholarship_id, scholarship_version) in self._keys


INDEXED = FakeIndex(("1024", 3))


def quote_opinion(request: ConditionAnalysisRequest, condition: ConditionInput) -> ConditionResult:
    """조건의 인용문을 본문 근거로 그대로 돌려주는 가짜 의견."""
    return ConditionResult(
        condition_id=condition.condition_id,
        status=ConditionStatus.NEEDS_REVIEW,
        reason="입력된 학생 정보로는 확인할 수 없습니다.",
        evidence=[Evidence(quote=condition.source_quote, source_location=SourceLocation())],
    )


def post(analyzer: ConditionAnalyzer | None, request: object):
    app = create_app(condition_analyze=analyzer)
    with TestClient(app, follow_redirects=False) as client:
        return client.post(URL, json=request)


def accepted(request: dict, response) -> str | None:
    return backend_rejection(request, response.json(), body=BODY, document_ids=DOCUMENT_IDS)


# ---------- 200 ----------


def test_each_condition_gets_one_result_in_request_order():
    request = make_request()

    response = post(ConditionAnalyzer(INDEXED, quote_opinion), request)

    assert response.status_code == 200
    assert_same_json(
        response.json(),
        {
            "scholarshipId": "1024",
            "scholarshipVersion": 3,
            "results": [
                {
                    "conditionId": "58211",
                    "status": "NEEDS_REVIEW",
                    "reason": "입력된 학생 정보로는 확인할 수 없습니다.",
                    "evidence": [
                        {
                            "quote": "학자금 지원구간 4구간 이하 또는 차상위계층",
                            "sourceLocation": {"documentId": None, "page": None, "section": None},
                        }
                    ],
                },
                {
                    "conditionId": "58212",
                    "status": "NEEDS_REVIEW",
                    "reason": "입력된 학생 정보로는 확인할 수 없습니다.",
                    "evidence": [
                        {
                            "quote": "학과장이 추천한 자",
                            "sourceLocation": {"documentId": None, "page": None, "section": None},
                        }
                    ],
                },
            ],
        },
    )
    assert accepted(request, response) is None


def test_condition_without_an_opinion_is_filled_with_the_fixed_reason():
    def only_first(request, condition):
        return quote_opinion(request, condition) if condition.condition_id == "58211" else None

    request = make_request()

    response = post(ConditionAnalyzer(INDEXED, only_first), request)

    assert response.status_code == 200
    first, second = response.json()["results"]
    assert first["evidence"]
    assert second == {
        "conditionId": "58212",
        "status": "NEEDS_REVIEW",
        "reason": NO_EVIDENCE_REASON,
        "evidence": [],
    }
    assert NO_EVIDENCE_REASON == "판단에 필요한 근거를 원문에서 찾지 못했어요."
    assert accepted(request, response) is None


def test_one_failing_condition_does_not_drop_the_others():
    def fails_on_second(request, condition):
        if condition.condition_id == "58212":
            raise RuntimeError("학과장이 추천한 자")
        return quote_opinion(request, condition)

    request = make_request()

    response = post(ConditionAnalyzer(INDEXED, fails_on_second), request)

    assert response.status_code == 200
    assert [result["evidence"] != [] for result in response.json()["results"]] == [True, False]
    assert accepted(request, response) is None


def test_opinion_for_another_condition_is_replaced_with_the_fallback():
    def always_first(request, condition):
        return quote_opinion(request, request.conditions[0])

    request = make_request()

    response = post(ConditionAnalyzer(INDEXED, always_first), request)

    assert response.status_code == 200
    assert [result["conditionId"] for result in response.json()["results"]] == ["58211", "58212"]
    assert response.json()["results"][1]["evidence"] == []
    assert accepted(request, response) is None


def test_empty_profile_and_missing_texts_are_accepted():
    request = make_request(
        studentProfile={},
        conditions=[
            {"conditionId": "58211", "field": "other", "description": None, "sourceQuote": None},
            {"conditionId": "58212", "field": "other"},
        ],
    )
    seen = []

    def remember(request, condition):
        seen.append((condition.description, condition.source_quote, request.student_profile))
        return ConditionResult(
            condition_id=condition.condition_id,
            status=ConditionStatus.NEEDS_REVIEW,
            reason="확인할 수 없습니다.",
            evidence=[],
        )

    response = post(ConditionAnalyzer(INDEXED, remember), request)

    assert response.status_code == 200
    assert seen == [(None, None, {}), (None, None, {})]
    assert accepted(request, response) is None


@pytest.mark.parametrize("profile", [None, "missing"])
def test_missing_profile_is_read_as_empty(profile):
    request = make_request(studentProfile=profile)
    if profile == "missing":
        del request["studentProfile"]

    parsed = ConditionAnalysisRequest.model_validate(request)

    assert parsed.student_profile == {}


def test_unknown_request_fields_are_ignored():
    request = make_request(traceId="abc")
    request["conditions"][0]["operator"] = "TEXT"

    response = post(ConditionAnalyzer(INDEXED, quote_opinion), request)

    assert response.status_code == 200
    assert accepted(make_request(), response) is None


def test_request_without_conditions_gets_an_empty_result_list():
    request = make_request(conditions=[])

    response = post(ConditionAnalyzer(INDEXED, quote_opinion), request)

    assert response.status_code == 200
    assert response.json() == {"scholarshipId": "1024", "scholarshipVersion": 3, "results": []}
    assert accepted(request, response) is None


# ---------- 200이 아닌 응답 ----------


def test_missing_index_is_404():
    response = post(ConditionAnalyzer(INDEXED, quote_opinion), make_request(scholarshipId="9999"))

    assert response.status_code == 404


def test_another_version_of_the_index_is_404():
    response = post(ConditionAnalyzer(INDEXED, quote_opinion), make_request(scholarshipVersion=4))

    assert response.status_code == 404


def test_default_app_has_no_index():
    response = post(None, make_request())

    assert response.status_code == 404


def test_no_opinion_at_all_is_503():
    response = post(ConditionAnalyzer(INDEXED), make_request())

    assert response.status_code == 503


def test_unexpected_error_is_503_and_keeps_the_message_out_of_the_log(caplog):
    class BrokenIndex:
        def has(self, scholarship_id, scholarship_version):
            raise RuntimeError("학과장이 추천한 자")

    with caplog.at_level(logging.INFO):
        response = post(ConditionAnalyzer(BrokenIndex(), quote_opinion), make_request())

    assert response.status_code == 503
    assert "학과장" not in caplog.text
    assert "RuntimeError" in caplog.text


@pytest.mark.parametrize(
    "request_json",
    [
        pytest.param(make_request(scholarshipId=1024), id="scholarshipId가 숫자"),
        pytest.param(make_request(scholarshipVersion="3"), id="scholarshipVersion이 문자열"),
        pytest.param(make_request(conditions=None), id="conditions 없음"),
        pytest.param(
            make_request(conditions=[{"conditionId": 58211, "field": "other"}]),
            id="conditionId가 숫자",
        ),
        pytest.param(
            make_request(
                conditions=[
                    {"conditionId": "58211", "field": "other"},
                    {"conditionId": "58211", "field": "grade"},
                ]
            ),
            id="conditionId 중복",
        ),
        pytest.param(make_request(studentProfile=[1]), id="studentProfile이 객체가 아님"),
    ],
)
def test_malformed_request_is_422(request_json):
    response = post(ConditionAnalyzer(INDEXED, quote_opinion), request_json)

    assert response.status_code == 422


def test_trailing_slash_is_not_redirected_to_a_result():
    app = create_app(condition_analyze=ConditionAnalyzer(INDEXED, quote_opinion))
    with TestClient(app, follow_redirects=False) as client:
        response = client.post(URL + "/", json=make_request())

    assert response.status_code != 200


# ---------- 로그 ----------


def test_log_has_counts_but_no_profile_or_quotes(caplog):
    request = make_request(studentProfile={"specialEligibility": "NEAR_POOR"})

    with caplog.at_level(logging.INFO):
        post(ConditionAnalyzer(INDEXED, quote_opinion), request)

    assert "conditions=2 withEvidence=2 noEvidence=0 failed=0" in caplog.text
    for secret in ("NEAR_POOR", "학과장", "차상위", "58211"):
        assert secret not in caplog.text


# ---------- 응답 모델이 Backend 규칙을 먼저 막는다 ----------


def test_verdict_without_evidence_cannot_be_built():
    with pytest.raises(ValidationError):
        ConditionResult(
            condition_id="1", status=ConditionStatus.MET, reason="충족합니다.", evidence=[]
        )


@pytest.mark.parametrize("reason", ["", "   ", "\n"])
def test_blank_reason_cannot_be_built(reason):
    with pytest.raises(ValidationError):
        ConditionResult(
            condition_id="1", status=ConditionStatus.NEEDS_REVIEW, reason=reason, evidence=[]
        )


@pytest.mark.parametrize("quote", ["", "  ", "　\n"])
def test_blank_quote_cannot_be_built(quote):
    with pytest.raises(ValidationError):
        Evidence(quote=quote, source_location=SourceLocation())


def test_page_below_one_cannot_be_built():
    with pytest.raises(ValidationError):
        Evidence(quote="재학생", source_location=SourceLocation(document_id="731", page=0))


def test_evidence_without_a_location_cannot_be_built():
    with pytest.raises(ValidationError):
        Evidence(quote="재학생", source_location=None)


# ---------- Backend 규칙을 옮긴 검사 자체 ----------


def good_reply() -> dict:
    return {
        "scholarshipId": "1024",
        "scholarshipVersion": 3,
        "results": [
            {
                "conditionId": "58211",
                "status": "MET",
                "reason": "가능합니다.",
                "evidence": [
                    {
                        "quote": "학자금  지원구간 4구간 이하\n또는 차상위계층",
                        "sourceLocation": {"documentId": None, "page": None, "section": None},
                    }
                ],
            },
            {
                "conditionId": "58212",
                "status": "NEEDS_REVIEW",
                "reason": "확인이 필요합니다.",
                "evidence": [
                    {
                        "quote": "첨부에만 있는 문장",
                        "sourceLocation": {"documentId": "731", "page": 2, "section": None},
                    }
                ],
            },
        ],
    }


def test_backend_rules_accept_a_good_reply():
    assert (
        backend_rejection(make_request(), good_reply(), body=BODY, document_ids=DOCUMENT_IDS)
        is None
    )


def _change(path: list, value: object) -> dict:
    reply = good_reply()
    target = reply
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return reply


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (_change(["scholarshipId"], "1025"), "scholarshipId"),
        (_change(["scholarshipId"], 1024), "scholarshipId·scholarshipVersion의 타입"),
        (_change(["scholarshipVersion"], 4), "scholarshipVersion"),
        (_change(["results"], good_reply()["results"][:1]), "results의 개수"),
        (_change(["results", 1, "conditionId"], "58211"), "conditionId"),
        (_change(["results", 0, "status"], "UNKNOWN"), "status"),
        (_change(["results", 0, "reason"], " "), "reason"),
        (_change(["results", 0, "evidence"], None), "evidence"),
        (_change(["results", 0, "evidence"], []), "evidence 없는 판정"),
        (_change(["results", 0, "evidence", 0, "sourceLocation"], None), "sourceLocation"),
        (_change(["results", 0, "evidence", 0, "quote"], " \n "), "빈 quote"),
        (_change(["results", 0, "evidence", 0, "quote"], "공고에 없는 문장"), "본문에 없는 quote"),
        (_change(["results", 1, "evidence", 0, "sourceLocation", "page"], 0), "page"),
        (
            _change(["results", 1, "evidence", 0, "sourceLocation", "documentId"], "999"),
            "연결되지 않은 documentId",
        ),
        (_change(["results", 0, "confidence"], 0.9), "result의 모양"),
        (_change(["model"], "x"), "응답의 모양"),
    ],
)
def test_backend_rules_reject_a_broken_reply(reply, reason):
    assert backend_rejection(make_request(), reply, body=BODY, document_ids=DOCUMENT_IDS) == reason
