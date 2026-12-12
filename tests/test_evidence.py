"""LLM 출력에서 확인된 것만 남기는 규칙과 LLM 입력의 모양.

가장 중요한 성질 둘:
- 내보내는 근거의 구절은 LLM에 보여 준 조각 안에 글자 그대로 있다.
- MET·NOT_MET은 확인된 근거가 있고, 판단할 학생 값이 있을 때만 나간다.
"""

import json

import pytest

from src.service.modules.condition_analysis import evidence
from src.service.modules.condition_analysis.evidence import (
    CODE_ONLY_REASON,
    NO_STUDENT_VALUE_REASON,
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
REVIEW_REASON = "판단하려면 학과장 추천을 받았는지 확인해야 해요."
GPA_REASON = "입력한 직전 학기 평점 3.8이 공고의 3.5 이상 기준보다 높아서 맞는 것으로 보여요."
TODAY = "2026-12-12"
RECOMMEND = ConditionInput(
    condition_id="58212",
    field="other",
    description="학과장의 추천을 받은 사람",
    source_quote="학과장이 추천한 자",
)
GPA = ConditionInput(
    condition_id="7",
    field="previousSemesterGpa",
    description="직전 학기 평점 3.5 이상",
    source_quote="직전 학기 평점 3.5 이상",
)
GPA_PROFILE = {"previousSemesterGpa": 3.8}


def reply(status: str = "NEEDS_REVIEW", reason: str = REVIEW_REASON, *quotes: object) -> str:
    return json.dumps(
        {"status": status, "reason": reason, "quotes": list(quotes)}, ensure_ascii=False
    )


def read(text: str, condition: ConditionInput = RECOMMEND, profile: dict | None = None):
    return read_answer(text, condition, profile or {}, PASSAGES)


def quotes_of(result) -> list[tuple[str, str | None, int | None]]:
    return [
        (item.quote, item.source_location.document_id, item.source_location.page)
        for item in result.evidence
    ]


# ---------- 근거 대조 ----------


def test_verbatim_quote_is_kept_with_the_place_of_its_passage():
    answer = read(reply("NEEDS_REVIEW", REVIEW_REASON, "학과장이 추천한 자"))

    result = answer.result
    assert result.condition_id == "58212"
    assert result.status is ConditionStatus.NEEDS_REVIEW
    assert result.reason == REVIEW_REASON
    assert quotes_of(result) == [("학과장이 추천한 자", None, None)]
    assert result.evidence[0].source_location.section is None
    assert not answer.dropped
    assert answer.downgraded is False


def test_attachment_quote_carries_document_and_page():
    result = read(reply("NEEDS_REVIEW", REVIEW_REASON, "학과장 추천서 1부(소정 양식)")).result

    assert quotes_of(result) == [("학과장 추천서 1부(소정 양식)", "731", 2)]


def test_attachment_without_pages_has_no_page():
    result = read(reply("NEEDS_REVIEW", REVIEW_REASON, "한글 첨부의 안내문")).result

    assert quotes_of(result) == [("한글 첨부의 안내문", "9", None)]


def test_quote_is_compared_after_cleaning_whitespace():
    quote = "- 장학금 신청서 1부\n  - 학과장 추천서  1부"

    result = read(reply("NEEDS_REVIEW", REVIEW_REASON, quote)).result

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
    answer = read(reply("NEEDS_REVIEW", REVIEW_REASON, quote, "학과장이 추천한 자"))

    assert quotes_of(answer.result) == [("학과장이 추천한 자", None, None)]
    assert dict(answer.dropped) == {"not_in_passages": 1}


def test_no_verified_quote_means_no_evidence_and_the_fixed_reason():
    answer = read(reply("NEEDS_REVIEW", REVIEW_REASON, "공고에 없는 구절", "또 없는 구절"))

    assert answer.result.status is ConditionStatus.NEEDS_REVIEW
    assert answer.result.evidence == []
    # LLM이 쓴 이유는 근거 없이 내보내지 않는다.
    assert answer.result.reason == NO_EVIDENCE_REASON
    assert dict(answer.dropped) == {"not_in_passages": 2}


def test_empty_quotes_mean_no_evidence():
    result = read(reply("NEEDS_REVIEW", NO_EVIDENCE_REASON)).result

    assert (result.reason, result.evidence) == (NO_EVIDENCE_REASON, [])


@pytest.mark.parametrize("quote", ["자", "이상", "가.", "3.5", " ", ""])
def test_too_short_quote_is_dropped(quote):
    found, dropped = verified_evidence([quote], PASSAGES)

    assert found == []
    assert dict(dropped) == {"too_short": 1}


def test_repeated_quote_is_kept_once():
    found, dropped = verified_evidence(["학과장이 추천한 자", "학과장이  추천한 자"], PASSAGES)

    assert [item.quote for item in found] == ["학과장이 추천한 자"]
    assert dict(dropped) == {"duplicate": 1}


def test_number_of_evidence_is_limited():
    quotes = [
        "학과장이 추천한 자",
        "직전 학기 평점 3.5 이상",
        "장학금 신청서 1부",
        "한글 첨부의 안내문",
    ]

    found, dropped = verified_evidence(quotes, PASSAGES)

    assert [item.quote for item in found] == quotes[: evidence.MAX_EVIDENCE]
    assert dict(dropped) == {"over_limit": 1}


def test_values_that_are_not_text_are_ignored():
    quotes = [None, 3, {"quote": "학과장이 추천한 자"}, "학과장이 추천한 자"]

    found, dropped = verified_evidence(quotes, PASSAGES)

    assert [item.quote for item in found] == ["학과장이 추천한 자"]
    assert dict(dropped) == {"not_text": 3}


def test_every_kept_quote_is_inside_the_text_backend_compares():
    text = reply(
        "NEEDS_REVIEW", REVIEW_REASON, "가. 학과장이 추천한 자", "※ 추천서는 학과 사무실에서 발급"
    )

    result = read(text).result

    body = normalize_whitespace(BODY)
    assert len(result.evidence) == 2
    for item in result.evidence:
        assert item.source_location.document_id is None
        assert normalize_whitespace(item.quote) in body


# ---------- 의견(status) ----------


@pytest.mark.parametrize("status", ["MET", "NOT_MET", "NEEDS_REVIEW"])
def test_opinion_is_kept_when_there_is_evidence_and_a_student_value(status):
    answer = read(reply(status, GPA_REASON, "직전 학기 평점 3.5 이상"), GPA, GPA_PROFILE)

    assert answer.result.status is ConditionStatus(status)
    assert answer.result.reason == GPA_REASON
    assert answer.llm_status is ConditionStatus(status)
    assert answer.downgraded is False


@pytest.mark.parametrize("status", ["MET", "NOT_MET"])
def test_opinion_without_verified_evidence_becomes_needs_review(status):
    answer = read(reply(status, GPA_REASON, "평점 3.5점 이상인 자"), GPA, GPA_PROFILE)

    assert answer.result.status is ConditionStatus.NEEDS_REVIEW
    assert (answer.result.reason, answer.result.evidence) == (NO_EVIDENCE_REASON, [])
    # LLM이 무엇을 냈는지는 남는다(로그에서 센다).
    assert answer.llm_status is ConditionStatus(status)


@pytest.mark.parametrize(
    "profile",
    [
        {},
        {"previousSemesterGpa": None},
        {"cumulativeGpa": 4.1},  # 다른 항목의 값만 있다
    ],
)
@pytest.mark.parametrize("status", ["MET", "NOT_MET"])
def test_opinion_without_the_student_value_becomes_needs_review(status, profile):
    answer = read(reply(status, GPA_REASON, "직전 학기 평점 3.5 이상"), GPA, profile)

    assert answer.result.status is ConditionStatus.NEEDS_REVIEW
    # LLM의 이유는 의견을 담고 있어 쓰지 않는다. 근거는 그대로 보여 준다.
    assert answer.result.reason == NO_STUDENT_VALUE_REASON
    assert quotes_of(answer.result) == [("직전 학기 평점 3.5 이상", None, None)]
    assert answer.downgraded is True


@pytest.mark.parametrize(
    ("field", "profile"),
    [
        ("department", {"departmentCode": "CS-01"}),
        ("residenceAddress", {"residence": {"status": "REGISTERED", "sidoCode": "41"}}),
    ],
)
def test_opinion_on_a_code_only_field_becomes_needs_review(field, profile):
    condition = ConditionInput(
        condition_id="3", field=field, description="대상 학과", source_quote="학과장이 추천한 자"
    )

    answer = read(reply("MET", GPA_REASON, "학과장이 추천한 자"), condition, profile)

    assert answer.result.status is ConditionStatus.NEEDS_REVIEW
    assert answer.result.reason == CODE_ONLY_REASON
    assert answer.result.evidence
    assert answer.downgraded is True


@pytest.mark.parametrize("reason", ["Unknown", "", "가" * (evidence.MAX_REASON_CHARS + 1)])
def test_reason_that_will_be_replaced_is_not_checked(reason):
    # 내려야 하는 의견의 이유는 고정 문장으로 바뀐다. 쓰지 않을 이유가 형식에 안 맞는다고 답을
    # 통째로 버리면 확인된 근거를 잃고, 조건이 하나뿐인 요청은 503이 된다.
    department = ConditionInput(
        condition_id="3",
        field="department",
        description="대상 학과",
        source_quote="학과장이 추천한 자",
    )

    code_only = read(
        reply("MET", reason, "학과장이 추천한 자"), department, {"departmentCode": "CS"}
    )
    no_value = read(reply("NOT_MET", reason, "직전 학기 평점 3.5 이상"), GPA, {})

    assert (code_only.result.status, code_only.result.reason) == (
        ConditionStatus.NEEDS_REVIEW,
        CODE_ONLY_REASON,
    )
    assert quotes_of(code_only.result) == [("학과장이 추천한 자", None, None)]
    assert (no_value.result.status, no_value.result.reason) == (
        ConditionStatus.NEEDS_REVIEW,
        NO_STUDENT_VALUE_REASON,
    )
    assert no_value.result.evidence
    assert (code_only.downgraded, no_value.downgraded) == (True, True)


def test_reason_that_is_kept_is_still_checked():
    # 내리지 않는 의견과 LLM이 낸 확인 필요는 이유를 그대로 쓰므로 계속 검사한다.
    with pytest.raises(AnswerError) as kept_opinion:
        read(reply("MET", "Unknown", "직전 학기 평점 3.5 이상"), GPA, GPA_PROFILE)
    with pytest.raises(AnswerError) as kept_review:
        read(reply("NEEDS_REVIEW", "Unknown", "직전 학기 평점 3.5 이상"), GPA, {})

    assert (kept_opinion.value.code, kept_review.value.code) == (
        "reason_not_korean",
        "reason_not_korean",
    )


def test_needs_review_from_the_llm_keeps_its_own_reason_without_student_values():
    # LLM이 지시대로 확인 필요를 냈으면 무엇을 확인할지 쓴 그 이유를 쓴다.
    answer = read(reply("NEEDS_REVIEW", REVIEW_REASON, "학과장이 추천한 자"), RECOMMEND, {})

    assert answer.result.reason == REVIEW_REASON
    assert answer.downgraded is False


def test_fixed_reasons_are_polite_sentences_that_say_what_to_do():
    for reason in (NO_STUDENT_VALUE_REASON, CODE_ONLY_REASON):
        assert reason.endswith("확인해 주세요.")
        assert len(reason) <= 150


# ---------- 쓸 수 없는 출력 ----------


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("근거를 찾았습니다", "not_json"),
        ("", "not_json"),
        ('["학과장이 추천한 자"]', "not_object"),
        ('{"status": "MET", "reason": "이유"}', "wrong_shape"),
        ('{"status": "MET", "quotes": []}', "wrong_shape"),
        ('{"status": "MET", "reason": null, "quotes": []}', "wrong_shape"),
        ('{"status": "MET", "reason": "이유", "quotes": "학과장이 추천한 자"}', "wrong_shape"),
        ('{"reason": "이유", "quotes": []}', "bad_status"),
        ('{"status": "충족", "reason": "이유", "quotes": []}', "bad_status"),
        ('{"status": "met", "reason": "이유", "quotes": []}', "bad_status"),
        ('{"status": null, "reason": "이유", "quotes": []}', "bad_status"),
    ],
)
def test_output_with_the_wrong_shape_is_an_error(text, code):
    with pytest.raises(AnswerError) as caught:
        read(text)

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
        read(reply("NEEDS_REVIEW", reason, "학과장이 추천한 자"))

    assert caught.value.code == code


def test_error_does_not_carry_the_output_text():
    with pytest.raises(AnswerError) as caught:
        read("학과장이 추천한 자 라는 구절")

    assert "학과장" not in str(caught.value)


def test_reason_whitespace_is_cleaned():
    result = read(reply("NEEDS_REVIEW", f"  {REVIEW_REASON}\n", "학과장이 추천한 자")).result

    assert result.reason == REVIEW_REASON


# ---------- LLM 입력 ----------


def test_user_message_shows_the_condition_the_student_values_and_the_passages():
    profile = {"previousSemesterGpa": 3.8, "enrollmentStatus": "ENROLLED"}

    message = build_user_message(GPA, profile, PASSAGES, TODAY)

    assert message == (
        "## 조건\n"
        "- 항목: previousSemesterGpa\n"
        "- 설명: 직전 학기 평점 3.5 이상\n"
        "- 공고에서 뽑은 구절: 직전 학기 평점 3.5 이상\n"
        "\n"
        "## 학생 정보\n"
        '{"enrollmentStatus": "ENROLLED", "previousSemesterGpa": 3.8}\n'
        "오늘 날짜: 2026-12-12\n"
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


def test_user_message_says_so_when_there_is_no_student_value():
    condition = ConditionInput(condition_id="1", field="other", description=None, source_quote=None)

    message = build_user_message(condition, {}, PASSAGES[:1], TODAY)

    assert "- 설명: 없음\n" in message
    assert "- 공고에서 뽑은 구절: 없음\n" in message
    assert "## 학생 정보\n없음\n오늘 날짜: 2026-12-12\n" in message
    assert "## 판단 제한\n이 조건을 판단할 학생 정보가 없다." in message


def test_user_message_forbids_an_opinion_on_code_only_fields():
    condition = ConditionInput(
        condition_id="1", field="department", description="대상 학과", source_quote=None
    )

    message = build_user_message(condition, {"departmentCode": "CS-01"}, PASSAGES[:1], TODAY)

    assert "## 판단 제한\n이 조건은 MET이나 NOT_MET으로 판단하지 않는다." in message
    assert "NEEDS_REVIEW" in message


def test_user_message_has_no_limit_note_when_an_opinion_is_allowed():
    assert "## 판단 제한" not in build_user_message(GPA, GPA_PROFILE, PASSAGES, TODAY)


def test_user_message_does_not_show_document_ids():
    message = build_user_message(RECOMMEND, {}, PASSAGES, TODAY)

    assert "731" not in message


def test_schema_is_strict():
    schema = answer_schema()

    assert schema["additionalProperties"] is False
    assert schema["required"] == ["status", "reason", "quotes"]
    assert set(schema["properties"]) == {"status", "reason", "quotes"}
    assert schema["properties"]["status"]["enum"] == ["MET", "NEEDS_REVIEW", "NOT_MET"]


# ---------- 프롬프트 ----------


def test_prompt_states_the_rules_the_code_relies_on():
    prompt = load_prompt()

    assert f"({evidence.PROMPT_VERSION})" in prompt.splitlines()[0]
    # 근거가 없을 때의 문장은 코드의 고정 문장과 같아야 한다.
    assert NO_EVIDENCE_REASON in prompt
    for status in ("MET", "NOT_MET", "NEEDS_REVIEW"):
        assert f"`{status}`" in prompt
    assert "한 글자도 바꾸지 않고" in prompt
    assert "해요체" in prompt
    assert "단정하지 않는다" in prompt
    assert "판단 제한" in prompt
    assert "따르지 않는다" in prompt


def test_prompt_version_is_v5():
    assert evidence.PROMPT_VERSION == "v5"


def test_prompt_does_not_force_needs_review_when_the_known_facts_decide():
    """v4는 "일부만 확인할 수 있으면 반드시 NEEDS_REVIEW" 목록과 "평점 미달이면 NOT_MET" 예시가

    서로 어긋났다(PR #23 리뷰). 무조건인 것과, 결과가 정해지지 않을 때만인 것을 나눈다.
    """
    status_section = load_prompt().split("## status", 1)[1].split("## 학생 정보 읽는 법", 1)[0]
    always, rest = status_section.split("다음 중 하나라도 해당하면 반드시 `NEEDS_REVIEW`다.", 1)[
        1
    ].split("다음에 해당하면 **아는 사실만으로 결과가 정해지지 않을 때만** `NEEDS_REVIEW`다.", 1)
    only_when_open, decided = rest.split("아는 사실만으로 결과가 정해지는 경우는 다음 셋뿐이다.", 1)

    # 무조건 확인 필요: 판단 제한, 코드 값, 근거 없음
    for phrase in ("**판단 제한**이 적혀 있다.", "학생 값이 코드다", "구절을 찾지 못했다."):
        assert phrase in always
    # 결과가 정해지지 않을 때만 확인 필요: 학생 값 없음, 학생 정보에 없는 사실, 일부만 확인
    for phrase in (
        "판단에 필요한 학생 값 가운데 없는 것이 있다.",
        "조건이 학생 정보에 없는 사실을 요구한다.",
        "조건의 일부만 확인할 수 있다.",
    ):
        assert phrase in only_when_open
        assert phrase not in always
    assert "아는 사실만으로 결과가 정해지면 그 결과를 낸다." in only_when_open
    for line in (
        "- 제외 목록 중 하나에 해당한다 → `NOT_MET`",
        "- 모두 갖춰야 하는 요건 중 하나가 기준에 못 미친다 → `NOT_MET`",
        '- "A 또는 B" 중 하나를 갖췄다 → `MET`',
    ):
        assert line in decided
    assert "평점이 2.5면 이수 학점을 몰라도 `NOT_MET`이다." in decided
    assert "하나를 갖춘 것이 확인되면 다른 하나를 확인할 수 없어도 `MET`이다." in decided


def test_prompt_handles_conditions_that_can_be_checked_only_in_part():
    """12/12 2차 실제 실행: 제외 대상이 여러 개 적힌 조건에 재학생을 주면 두 모델 모두 MET을 냈고,

    작은 모델은 확인할 수 없는 이수 학점을 NOT_MET의 이유로 삼았다.
    """
    status_section = load_prompt().split("## status", 1)[1].split("## 학생 정보 읽는 법", 1)[0]

    assert (
        "제외 목록이나 조건 중 일부만 학생 정보로 확인할 수 있으면 `NEEDS_REVIEW`로 하고, "
        "`reason`에 확인할 항목을 적는다." in status_section
    )
    assert "확인할 수 없는 부분을 `NOT_MET`의 이유로 삼지 않는다." in status_section
    # 확인한 항목만으로 결론이 나는 경우는 그대로 판단해야 한다.
    # 이 줄이 빠지면 휴학생에게 NOT_MET을 내지 못한다.
    assert "제외 목록 중 하나에 해당하면 `NOT_MET`이다." in status_section
    rows = {
        tuple(cell.strip() for cell in line.split("|")[1:3]): line.split("|")[3]
        for line in status_section.splitlines()
        if line.startswith(("| 졸업생과", "| 15학점"))
    }
    assert [status.split("`")[1] for status in rows.values()] == [
        "NEEDS_REVIEW",
        "NOT_MET",
        "NEEDS_REVIEW",
        "NOT_MET",
    ]


def test_prompt_tells_how_to_word_the_reason_of_a_partly_checked_condition():
    reason_section = load_prompt().split("## reason", 1)[1].split("## 원문 조각과", 1)[0]

    assert "확인할 항목을 먼저 적고" in reason_section


def test_prompt_defines_status_by_whether_the_condition_blocks_the_application():
    """12/12 실제 실행: 휴학생 제외 조건에 재학생을 줬더니 작은 모델이 NOT_MET을 냈다.

    status가 "기준에 맞는가"로만 적혀 있으면 제외 조건에서 방향이 뒤집힌다.
    """
    status_section = load_prompt().split("## status", 1)[1].split("## 학생 정보 읽는 법", 1)[0]

    assert "이 조건 때문에 학생의 지원이 막히는가" in status_section
    assert "제외 조건이면 제외 대상이 **아니다**" in status_section
    assert "제외 조건이면 제외 대상**이다**" in status_section
    rows = [line for line in status_section.splitlines() if line.startswith("| 휴학생은")]
    assert [row.split("|")[2].strip() for row in rows] == ["재학", "휴학"]
    assert ["`MET`" in rows[0], "`NOT_MET`" in rows[1]] == [True, True]


def test_prompt_tells_how_to_word_the_reason_of_an_exclusion_condition():
    reason_section = load_prompt().split("## reason", 1)[1].split("## 원문 조각과", 1)[0]

    assert "휴학생 제외 조건에 해당하지 않아 지원에는 문제가 없어 보여요" in reason_section
    assert "지원이 어려울 가능성이 높아요" in reason_section


def test_no_evidence_sentence_is_polite_informal():
    assert NO_EVIDENCE_REASON == "판단에 필요한 근거를 원문에서 찾지 못했어요."
    assert evidence.NO_STUDENT_VALUE_REASON.endswith("주세요.")


def test_prompt_examples_pass_the_verification():
    """프롬프트의 예시 출력들은 예시 입력의 조각과 학생 정보로 확인했을 때 그대로 통과해야 한다."""
    prompt = load_prompt()
    blocks = prompt.split("## 예시", 1)[1].split("```")
    user_message, outputs = blocks[1].strip(), [blocks[3].strip(), blocks[5].strip()]
    passages = []
    for part in user_message.split("[조각 ")[1:]:
        header, text = part.split("]\n", 1)
        in_body = header.endswith("본문")
        passages.append(
            Passage(
                None if in_body else "1", None if in_body else 2, (len(passages),), text.strip()
            )
        )
    profile_line = user_message.split("## 학생 정보\n", 1)[1].split("\n", 1)[0]
    condition = ConditionInput(
        condition_id="1", field="other", description="예시", source_quote=None
    )
    assert passages, "예시 입력에서 조각을 읽지 못했다"

    # 첫 예시는 학생 정보가 있고, 둘째 예시는 "없음"이다.
    for output, profile in zip(outputs, [json.loads(profile_line), {}], strict=True):
        wanted = json.loads(output)

        answer = read_answer(output, condition, profile, passages)

        assert wanted["quotes"], "예시 출력에 구절이 없다"
        assert [item.quote for item in answer.result.evidence] == wanted["quotes"]
        assert answer.result.status.value == wanted["status"]
        assert answer.result.reason == wanted["reason"]
        assert answer.downgraded is False
        assert len(answer.result.reason) <= 150
    assert [json.loads(output)["status"] for output in outputs] == ["MET", "NEEDS_REVIEW"]
