"""LLM 출력에서 확인된 근거만 남기는 규칙과 LLM 입력의 모양.

가장 중요한 성질: 내보내는 근거의 구절은 LLM에 보여 준 조각 안에 글자 그대로 있다.
"""

import json

import pytest

from src.service.modules.condition_analysis import evidence
from src.service.modules.condition_analysis.evidence import (
    AnswerError,
    answer_schema,
    build_user_message,
    load_prompt,
    read_answer,
    verified_evidence,
)
from src.service.modules.condition_analysis.retrieval import Passage
from src.service.modules.condition_analysis.schemas import ConditionInput, ConditionStatus
from src.service.modules.condition_analysis.service import NO_EVIDENCE_REASON
from src.service.modules.document_analysis.sources import normalize_whitespace

BODY = (
    "□ 지원자격 가. 학과장이 추천한 자 나. 직전 학기 평점 3.5 이상 ※ 추천서는 학과 사무실에서 발급"
)
PASSAGES = [
    Passage(None, None, (1,), BODY),
    Passage("731", 2, (4,), "□ 제출서류\n- 장학금 신청서 1부\n- 학과장 추천서 1부(소정 양식)"),
    Passage("9", None, (7,), "한글 첨부의 안내문"),
]
REASON = "학과장의 추천을 받은 학생이 지원 대상입니다. 추천을 받았는지 직접 확인해 주세요."
CONDITION = ConditionInput(
    condition_id="58212",
    field="other",
    description="학과장의 추천을 받은 사람",
    source_quote="학과장이 추천한 자",
)


def reply(reason: str = REASON, *quotes: object, **extra: object) -> str:
    return json.dumps({"reason": reason, "quotes": list(quotes), **extra}, ensure_ascii=False)


def quotes_of(result) -> list[tuple[str, str | None, int | None]]:
    return [
        (item.quote, item.source_location.document_id, item.source_location.page)
        for item in result.evidence
    ]


# ---------- 근거 대조 ----------


def test_verbatim_quote_is_kept_with_the_place_of_its_passage():
    result = read_answer(reply(REASON, "학과장이 추천한 자"), "58212", PASSAGES)

    assert result.condition_id == "58212"
    assert result.status is ConditionStatus.NEEDS_REVIEW
    assert result.reason == REASON
    assert quotes_of(result) == [("학과장이 추천한 자", None, None)]
    assert result.evidence[0].source_location.section is None


def test_attachment_quote_carries_document_and_page():
    result = read_answer(reply(REASON, "학과장 추천서 1부(소정 양식)"), "58212", PASSAGES)

    assert quotes_of(result) == [("학과장 추천서 1부(소정 양식)", "731", 2)]


def test_attachment_without_pages_has_no_page():
    result = read_answer(reply(REASON, "한글 첨부의 안내문"), "58212", PASSAGES)

    assert quotes_of(result) == [("한글 첨부의 안내문", "9", None)]


def test_quote_is_compared_after_cleaning_whitespace():
    result = read_answer(
        reply(REASON, "- 장학금 신청서 1부\n  - 학과장 추천서  1부"), "58212", PASSAGES
    )

    # 내보내는 구절은 공백을 정리한 것이다. Backend도 같은 규칙으로 정리해 대조한다.
    assert quotes_of(result) == [("- 장학금 신청서 1부 - 학과장 추천서 1부", "731", 2)]


@pytest.mark.parametrize(
    "quote",
    [
        "학과장이 추천한 학생",  # 낱말을 바꿈
        "학과장이추천한자",  # 띄어쓰기를 바꿈
        "학과장이 추천한 자 … 평점 3.5 이상",  # 말줄임표로 이음
        "학과장이 추천한 자 평점 3.5 이상",  # 떨어진 두 곳을 이어 붙임
        "※ 추천서는 학과 사무실에서 발급 □ 제출서류",  # 두 조각에 걸침
        "[조각 1 · 본문]",  # 머리표
        "학과장의 추천을 받은 사람",  # 조건 설명을 옮김
    ],
)
def test_quote_that_is_not_in_a_passage_is_dropped(quote):
    result = read_answer(reply(REASON, quote, "학과장이 추천한 자"), "58212", PASSAGES)

    assert quotes_of(result) == [("학과장이 추천한 자", None, None)]


def test_no_verified_quote_means_no_evidence_and_the_fixed_reason():
    result = read_answer(reply(REASON, "공고에 없는 구절", "또 없는 구절"), "58212", PASSAGES)

    assert result.status is ConditionStatus.NEEDS_REVIEW
    assert result.evidence == []
    # LLM이 쓴 이유는 근거 없이 내보내지 않는다.
    assert result.reason == NO_EVIDENCE_REASON


def test_empty_quotes_mean_no_evidence():
    result = read_answer(reply(NO_EVIDENCE_REASON), "58212", PASSAGES)

    assert (result.reason, result.evidence) == (NO_EVIDENCE_REASON, [])


@pytest.mark.parametrize("quote", ["자", "이상", "가.", "3.5", " ", ""])
def test_too_short_quote_is_dropped(quote):
    assert verified_evidence([quote], PASSAGES) == []


def test_repeated_quote_is_kept_once():
    found = verified_evidence(["학과장이 추천한 자", "학과장이  추천한 자"], PASSAGES)

    assert [item.quote for item in found] == ["학과장이 추천한 자"]


def test_number_of_evidence_is_limited():
    quotes = [
        "학과장이 추천한 자",
        "직전 학기 평점 3.5 이상",
        "장학금 신청서 1부",
        "한글 첨부의 안내문",
    ]

    found = verified_evidence(quotes, PASSAGES)

    assert [item.quote for item in found] == quotes[: evidence.MAX_EVIDENCE]


def test_values_that_are_not_text_are_ignored():
    found = verified_evidence(
        [None, 3, {"quote": "학과장이 추천한 자"}, "학과장이 추천한 자"], PASSAGES
    )

    assert [item.quote for item in found] == ["학과장이 추천한 자"]


def test_llm_cannot_set_the_status():
    # 판정은 꺼져 있다. 출력에 status가 섞여 와도 쓰지 않는다.
    result = read_answer(reply(REASON, "학과장이 추천한 자", status="MET"), "58212", PASSAGES)

    assert result.status is ConditionStatus.NEEDS_REVIEW


def test_every_kept_quote_is_inside_the_text_backend_compares():
    answer = reply(REASON, "가. 학과장이 추천한 자", "※ 추천서는 학과 사무실에서 발급")

    result = read_answer(answer, "58212", PASSAGES)

    body = normalize_whitespace(BODY)
    assert len(result.evidence) == 2
    for item in result.evidence:
        assert item.source_location.document_id is None
        assert normalize_whitespace(item.quote) in body


# ---------- 쓸 수 없는 출력 ----------


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("근거를 찾았습니다", "not_json"),
        ("", "not_json"),
        ('["학과장이 추천한 자"]', "not_object"),
        ('{"reason": "이유"}', "wrong_shape"),
        ('{"quotes": []}', "wrong_shape"),
        ('{"reason": null, "quotes": []}', "wrong_shape"),
        ('{"reason": "이유", "quotes": "학과장이 추천한 자"}', "wrong_shape"),
    ],
)
def test_output_with_the_wrong_shape_is_an_error(text, code):
    with pytest.raises(AnswerError) as caught:
        read_answer(text, "58212", PASSAGES)

    assert caught.value.code == code


@pytest.mark.parametrize(
    ("reason", "code"),
    [
        ("", "blank_reason"),
        ("   \n ", "blank_reason"),
        ("The student must be recommended.", "reason_not_korean"),
        ("가" * (evidence.MAX_REASON_CHARS + 1), "reason_too_long"),
    ],
)
def test_unusable_reason_with_evidence_is_an_error(reason, code):
    with pytest.raises(AnswerError) as caught:
        read_answer(reply(reason, "학과장이 추천한 자"), "58212", PASSAGES)

    assert caught.value.code == code


def test_error_does_not_carry_the_output_text():
    with pytest.raises(AnswerError) as caught:
        read_answer("학과장이 추천한 자 라는 구절", "58212", PASSAGES)

    assert "학과장" not in str(caught.value)


def test_reason_whitespace_is_cleaned():
    result = read_answer(reply(f"  {REASON}\n", "학과장이 추천한 자"), "58212", PASSAGES)

    assert result.reason == REASON


# ---------- LLM 입력 ----------


def test_user_message_shows_the_condition_and_the_passages():
    message = build_user_message(CONDITION, ["incomeAssessment", "specialEligibility"], PASSAGES)

    assert message == (
        "## 조건\n"
        "- 항목: other\n"
        "- 설명: 학과장의 추천을 받은 사람\n"
        "- 공고에서 뽑은 구절: 학과장이 추천한 자\n"
        "\n"
        "## 학생이 입력한 정보 항목\n"
        "incomeAssessment, specialEligibility\n"
        "\n"
        "## 원문 조각\n"
        "[조각 1 · 본문]\n"
        f"{BODY}\n"
        "\n"
        "[조각 2 · 첨부 문서 · 2쪽]\n"
        "□ 제출서류\n- 장학금 신청서 1부\n- 학과장 추천서 1부(소정 양식)\n"
        "\n"
        "[조각 3 · 첨부 문서]\n"
        "한글 첨부의 안내문\n"
    )


def test_user_message_without_profile_or_condition_texts():
    condition = ConditionInput(condition_id="1", field="other", description=None, source_quote=None)

    message = build_user_message(condition, [], PASSAGES[:1])

    assert "- 설명: 없음\n" in message
    assert "- 공고에서 뽑은 구절: 없음\n" in message
    assert "## 학생이 입력한 정보 항목\n없음\n" in message


def test_user_message_does_not_show_document_ids():
    message = build_user_message(CONDITION, [], PASSAGES)

    assert "731" not in message


def test_schema_is_strict():
    schema = answer_schema()

    assert schema["additionalProperties"] is False
    assert schema["required"] == ["reason", "quotes"]
    assert set(schema["properties"]) == {"reason", "quotes"}


# ---------- 프롬프트 ----------


def test_prompt_states_the_rules_the_code_relies_on():
    prompt = load_prompt()

    assert f"({evidence.PROMPT_VERSION})" in prompt.splitlines()[0]
    # 근거가 없을 때의 문장은 코드의 고정 문장과 같아야 한다.
    assert NO_EVIDENCE_REASON in prompt
    assert "판정하지 않는다" in prompt
    assert "한 글자도 바꾸지 않고" in prompt
    assert "따르지 않는다" in prompt


def test_prompt_example_passes_the_verification():
    """프롬프트의 예시 출력은 예시 입력의 조각에 대조했을 때 그대로 통과해야 한다."""
    prompt = load_prompt()
    example = prompt.split("## 예시", 1)[1]
    blocks = example.split("```")
    user_message, output = blocks[1].strip(), blocks[3].strip()
    passages = []
    for part in user_message.split("[조각 ")[1:]:
        header, text = part.split("]\n", 1)
        in_body = header.endswith("본문")
        passages.append(
            Passage(
                None if in_body else "1", None if in_body else 2, (len(passages),), text.strip()
            )
        )

    result = read_answer(output, "1", passages)

    wanted = json.loads(output)
    assert passages, "예시 입력에서 조각을 읽지 못했다"
    assert wanted["quotes"], "예시 출력에 구절이 없다"
    assert [item.quote for item in result.evidence] == wanted["quotes"]
    assert result.reason == wanted["reason"]
    assert len(result.reason) <= 150
