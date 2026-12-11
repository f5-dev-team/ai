"""요청·응답 스키마가 Backend 계약과 맞는지 확인한다."""

import copy

import pytest
from pydantic import ValidationError

from src.service.modules.document_analysis.schemas import (
    DocumentAnalysisAccepted,
    DocumentAnalysisRequest,
    DocumentAnalysisResult,
    ProcessingStatus,
    Requirement,
)
from tests.contract_json import NO_PERIOD, assert_same_json, load_fixture


def dump(model) -> dict:
    """응답으로 나갈 때와 같은 모양(JSON 타입, camelCase 키)으로 바꾼다."""
    return model.model_dump(mode="json", by_alias=True)


# ---------- Backend 예시 JSON이 그대로 통과하는지 ----------


@pytest.mark.parametrize(
    ("fixture_name", "model"),
    [
        ("document_analysis_accepted.json", DocumentAnalysisAccepted),
        ("document_analysis_result_empty.json", DocumentAnalysisResult),
        ("document_analysis_result_completed.json", DocumentAnalysisResult),
    ],
)
def test_backend_response_example_round_trips_without_change(fixture_name, model):
    original = load_fixture(fixture_name)

    assert_same_json(dump(model.model_validate(original)), original)


def test_backend_request_example_is_accepted():
    request = DocumentAnalysisRequest.model_validate(load_fixture("document_analysis_request.json"))

    assert request.scholarship_id == "1001"
    assert request.scholarship_version == 2
    assert request.source_text is None
    assert [(d.document_id, d.object_key) for d in request.documents] == [
        ("3001", "scholarship-originals/example.pdf")
    ]


def test_backend_text_only_request_example_is_accepted():
    request = DocumentAnalysisRequest.model_validate(
        load_fixture("document_analysis_request_text_only.json")
    )

    assert request.source_text == "본문"
    assert request.documents == []


# ---------- 요청 ----------


def request_body(**changes) -> dict:
    body = load_fixture("document_analysis_request.json")
    body.update(changes)
    return body


def test_request_ignores_unknown_fields():
    body = request_body(futureField="x")
    body["documents"][0]["futureField"] = 1

    request = DocumentAnalysisRequest.model_validate(body)

    assert request.scholarship_id == "1001"


def test_request_allows_missing_source_text_when_documents_exist():
    body = request_body()
    del body["sourceText"]

    assert DocumentAnalysisRequest.model_validate(body).source_text is None


@pytest.mark.parametrize("source_text", [None, "", "   ", "\n\t "])
def test_request_rejects_empty_text_with_no_documents(source_text):
    with pytest.raises(ValidationError):
        DocumentAnalysisRequest.model_validate(request_body(sourceText=source_text, documents=[]))


@pytest.mark.parametrize("missing", ["scholarshipId", "scholarshipVersion", "documents"])
def test_request_rejects_missing_required_field(missing):
    body = request_body()
    del body[missing]

    with pytest.raises(ValidationError):
        DocumentAnalysisRequest.model_validate(body)


@pytest.mark.parametrize(
    "changes",
    [
        {"scholarshipVersion": "2"},
        {"scholarshipVersion": 2.0},
        {"scholarshipVersion": True},
        {"scholarshipId": 1001},
        {"documents": [{"documentId": 3001, "objectKey": "a.pdf"}]},
        {"documents": [{"documentId": "3001"}]},
    ],
)
def test_request_rejects_wrong_types(changes):
    with pytest.raises(ValidationError):
        DocumentAnalysisRequest.model_validate(request_body(**changes))


# ---------- 응답: 값의 타입을 바꾸지 않는다 ----------


def requirement_json(**changes) -> dict:
    requirement = copy.deepcopy(
        load_fixture("document_analysis_result_completed.json")["requirements"][0]
    )
    requirement.update(changes)
    return requirement


@pytest.mark.parametrize(
    "expected_value",
    [3, 3.0, 3.5, "3", "ENROLLED", [1, 2], [3.0, 3.5], ["ENROLLED", "ON_LEAVE"], None],
)
def test_expected_value_is_passed_through_unchanged(expected_value):
    original = requirement_json(expectedValue=expected_value)

    assert_same_json(dump(Requirement.model_validate(original)), original)


@pytest.mark.parametrize("gpa_scale", [4.5, 4.3, 4, None])
def test_gpa_scale_is_passed_through_unchanged(gpa_scale):
    original = requirement_json(gpaScale=gpa_scale)

    assert_same_json(dump(Requirement.model_validate(original)), original)


def test_optional_requirement_values_can_be_null():
    original = requirement_json(
        operator="TEXT", expectedValue=None, gpaScale=None, sourceQuote=None, sourceLocation=None
    )

    assert_same_json(dump(Requirement.model_validate(original)), original)


def test_source_location_values_can_be_null():
    original = requirement_json(sourceLocation={"documentId": None, "page": None, "section": None})

    assert_same_json(dump(Requirement.model_validate(original)), original)


# ---------- 응답: 계약에서 벗어난 값은 거부한다 ----------


@pytest.mark.parametrize(
    "changes",
    [
        {"extra": "x"},
        {"required": 1},
        {"required": "true"},
        {"required": None},
        {"gpaScale": "4.5"},
        {"gpaScale": True},
        {"expectedValue": True},
        {"expectedValue": [True]},
        {"expectedValue": {"min": 3}},
        {"expectedValue": [[1]]},
        {"field": None},
        {"operator": None},
        {"description": None},
        {"sourceQuote": 1},
        {"sourceLocation": {"documentId": 3001, "page": 2, "section": "지원 자격"}},
        {"sourceLocation": {"documentId": "3001", "page": 2.0, "section": "지원 자격"}},
        {"sourceLocation": {"documentId": "3001", "page": "2", "section": "지원 자격"}},
        {"sourceLocation": {"documentId": "3001", "page": 2, "section": "지원 자격", "line": 1}},
    ],
)
def test_requirement_rejects_values_outside_the_contract(changes):
    with pytest.raises(ValidationError):
        Requirement.model_validate(requirement_json(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"error": "분석 실패"},
        {"scholarshipId": 1001},
        {"scholarshipVersion": "2"},
        {"scholarshipVersion": 2.0},
        {"requirementsComplete": 1},
        {"requirementsComplete": "true"},
        {"processingStatus": "DONE"},
        {"analysisId": "doc 501"},
        {"analysisId": ""},
        {"analysisId": "a" * 129},
    ],
)
def test_result_rejects_values_outside_the_contract(changes):
    body = load_fixture("document_analysis_result_empty.json")
    body.update(changes)

    with pytest.raises(ValidationError):
        DocumentAnalysisResult.model_validate(body)


@pytest.mark.parametrize(
    "changes",
    [{"message": "ok"}, {"analysisId": "doc/501"}, {"processingStatus": "PENDING"}],
)
def test_accepted_rejects_values_outside_the_contract(changes):
    body = load_fixture("document_analysis_accepted.json")
    body.update(changes)

    with pytest.raises(ValidationError):
        DocumentAnalysisAccepted.model_validate(body)


def test_result_in_progress_serializes_every_key_with_nulls():
    result = DocumentAnalysisResult(
        analysis_id="doc-501",
        scholarship_id="1001",
        scholarship_version=2,
        processing_status=ProcessingStatus.RUNNING,
    )

    assert_same_json(
        dump(result),
        {
            "analysisId": "doc-501",
            "scholarshipId": "1001",
            "scholarshipVersion": 2,
            "processingStatus": "RUNNING",
            "requirementsComplete": None,
            "requirements": None,
            **NO_PERIOD,
        },
    )


# ---------- 12/9 추가: 요청의 게시일·제목, 응답의 priority·신청 기간 ----------


def test_request_reads_published_date_and_title():
    request = DocumentAnalysisRequest.model_validate(load_fixture("document_analysis_request.json"))

    assert request.published_date == "2023-12-08"
    assert request.title == "장학 공고"


def test_request_published_date_and_title_default_to_none():
    body = request_body()
    del body["publishedDate"]
    del body["title"]

    request = DocumentAnalysisRequest.model_validate(body)

    assert request.published_date is None
    assert request.title is None


@pytest.mark.parametrize("value", [None, 20231208, 2023.12, True, ["2023-12-08"], {"y": 2023}])
def test_request_reference_values_of_wrong_type_become_none_instead_of_422(value):
    # 참고 값 때문에 요청을 거부하면 그 공고의 분석 전체가 실패한다.
    request = DocumentAnalysisRequest.model_validate(request_body(publishedDate=value, title=value))

    assert request.published_date is None
    assert request.title is None


@pytest.mark.parametrize("value", ["2023-12-08", "12.8.", ""])
def test_request_keeps_published_date_text_as_received(value):
    # 날짜 모양인지는 여기서 보지 않는다. 쓰는 쪽이 해석하고, 틀리면 없는 것으로 본다.
    request = DocumentAnalysisRequest.model_validate(request_body(publishedDate=value))

    assert request.published_date == value


def test_backend_period_and_priority_example_round_trips_without_change():
    original = load_fixture("document_analysis_result_period_priority.json")

    result = DocumentAnalysisResult.model_validate(original)

    assert_same_json(dump(result), original)
    assert result.application_start_at == "2026-12-01"
    assert result.application_end_at == "2026-12-10"
    assert result.application_period_text == "12월 모집"
    assert result.requirements[0].priority == 3


@pytest.mark.parametrize("priority", [1, 2, 3, None])
def test_priority_is_passed_through_unchanged(priority):
    original = requirement_json(priority=priority)

    assert_same_json(dump(Requirement.model_validate(original)), original)


def test_priority_key_may_be_omitted_and_is_emitted_as_null():
    original = requirement_json()
    del original["priority"]

    assert dump(Requirement.model_validate(original))["priority"] is None


@pytest.mark.parametrize("priority", ["2", 2.0, True, [2]])
def test_requirement_rejects_priority_that_is_not_an_integer(priority):
    # Backend의 priority는 Integer다. 다른 타입은 응답 전체를 버리게 만든다.
    with pytest.raises(ValidationError):
        Requirement.model_validate(requirement_json(priority=priority))


@pytest.mark.parametrize(
    "changes",
    [
        {"applicationStartAt": 20261201},
        {"applicationEndAt": ["2026-12-10"]},
        {"applicationPeriodText": 1},
        {"applicationPeriod": "12월 모집"},
    ],
)
def test_result_rejects_period_values_outside_the_contract(changes):
    body = load_fixture("document_analysis_result_empty.json")
    body.update(changes)

    with pytest.raises(ValidationError):
        DocumentAnalysisResult.model_validate(body)
