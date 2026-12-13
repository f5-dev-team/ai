"""프롬프트 파일과 구조화 출력 스키마가 Backend 계약의 이름과 어긋나지 않는지 확인한다."""

import json
import re

import pytest

from src.service.modules.document_analysis.contract_validator import (
    FIELDS,
    NATIONALITY_VALUES,
    OPERATORS,
)
from src.service.modules.document_analysis.extractor import (
    PERIOD_QUOTE_KEY,
    PROMPT_PATH,
    PROMPT_VERSION,
    build_json_schema,
    load_prompt,
)

CONDITION_KEYS = [
    "sourceQuote",
    "field",
    "operator",
    "expectedValue",
    "gpaScale",
    "required",
    "description",
]


def test_prompt_file_is_in_the_repository_and_not_empty():
    assert PROMPT_PATH.is_file()
    assert load_prompt().strip()
    assert f"({PROMPT_VERSION})" in load_prompt().splitlines()[0]


@pytest.mark.parametrize("name", sorted(FIELDS | OPERATORS))
def test_prompt_names_every_contract_field_and_operator(name):
    assert f"`{name}`" in load_prompt()


@pytest.mark.parametrize("key", CONDITION_KEYS)
def test_prompt_names_every_output_key(key):
    assert f"`{key}`" in load_prompt()


def test_prompt_has_no_snake_case_names():
    # 설계서의 옛 이름(previous_gpa 등)이나 Backend 프로필 이름이 섞이지 않게 한다.
    # 계약의 field·키 이름은 전부 camelCase라서 소문자에 밑줄이 든 이름은 하나도 없어야 한다.
    # 대문자 값(ON_LEAVE)은 계약의 정식 값이라 대상이 아니다.
    assert re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", load_prompt()) == []


@pytest.mark.parametrize(
    "value",
    ["ENROLLED", "ON_LEAVE", "GRADUATED", "OTHER", "MALE", "FEMALE", *sorted(NATIONALITY_VALUES)],
)
def test_prompt_lists_the_fixed_string_values(value):
    assert f'"{value}"' in load_prompt()


def _section(title: str) -> str:
    """프롬프트에서 `## 제목` 절의 본문만 꺼낸다."""
    _, _, rest = load_prompt().partition(f"## {title}\n")
    assert rest, f"절이 없음: {title}"
    return rest.split("\n## ", 1)[0]


def _subsection(title: str) -> str:
    """`## field와 값` 절에서 `### 제목` 아래의 본문만 꺼낸다."""
    _, _, rest = _section("field와 값").partition(f"### {title}\n")
    assert rest, f"절이 없음: {title}"
    return rest.split("\n### ", 1)[0]


@pytest.mark.parametrize("phrase", ["선발 순서", "동점자", "예산 소진", "다른 장학금", "잔여 예산"])
def test_prompt_excludes_selection_order_and_other_scholarships(phrase):
    # v2(12/5 실제 실행 결과): 선발 순서와 다른 장학금 문장이 조건으로 뽑혔다.
    assert phrase in _section("뽑지 않는 것")


def test_prompt_keeps_preference_items_as_optional_text():
    # 우대·가점 항목은 빼지 않고 required=false + TEXT로 남긴다(설계서 is_required 0 = 우대사항).
    section = _section("우대·가점 항목")

    assert "`required: false`" in section
    assert "`TEXT`" in section
    assert "가점" in section


def test_prompt_example_output_uses_only_contract_names():
    prompt = load_prompt()

    assert set(re.findall(r'"field": "([^"]+)"', prompt)) <= FIELDS
    assert set(re.findall(r'"operator": "([^"]+)"', prompt)) <= OPERATORS


def test_schema_enums_are_the_contract_validator_constants():
    condition = build_json_schema()["properties"]["conditions"]["items"]

    assert condition["properties"]["field"]["enum"] == sorted(FIELDS)
    assert condition["properties"]["operator"]["enum"] == sorted(OPERATORS)


def test_schema_condition_keys_are_the_contract_keys_with_quote_first():
    condition = build_json_schema()["properties"]["conditions"]["items"]

    # 모델은 스키마의 키 순서대로 쓴다. 원문 구절을 먼저 복사하게 한다.
    assert list(condition["properties"]) == CONDITION_KEYS


def _objects(schema: object):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for value in schema.values():
            yield from _objects(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from _objects(value)


def test_schema_follows_strict_mode_rules():
    objects = list(_objects(build_json_schema()))

    assert len(objects) == 2
    for schema in objects:
        # strict 모드: 모든 키가 required이고 추가 키를 받지 않는다.
        assert schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])


@pytest.mark.parametrize(
    "phrase",
    [
        "제출 서류",
        "서명",
        "발급",
        "면접",
        "서류 심사",
        "추천서 제출",
        "근로 수칙",
        "지급 횟수",
        "남 또는 여",
    ],
)
def test_prompt_excludes_documents_procedures_and_work_rules(phrase):
    # v3(12/5 운영 60건): 서류·절차·수칙 문장이 조건으로 뽑혀 공고당 조건이 수십 개가 됐다.
    assert phrase in _section("뽑지 않는 것")


def test_prompt_tells_qualification_from_procedure_before_the_output_rules():
    prompt = load_prompt()

    assert "누가 지원할 수 있는가" in _section("먼저 가르기: 자격인가, 절차인가")
    assert prompt.index("## 먼저 가르기") < prompt.index("## 출력")


def test_prompt_writes_exclusions_as_text_with_a_wrong_example():
    section = _section("값으로 옮기지 않는 경우")

    assert "제외" in section and "불가" in section
    assert "틀린 예" in section
    assert "지원할 수 없다" in section


def test_prompt_keeps_recommendation_only_when_it_is_the_qualification():
    section = _section("값으로 옮기지 않는 경우")

    assert "학과장이 추천한 자" in section
    assert "추천서 제출" in section


def test_prompt_does_not_split_mutually_exclusive_items_joined_by_and():
    section = _section("나누지 않는 경우: 서로 다른 조건의 OR")

    assert "기초생활수급자 및 차상위계층" in section
    assert "동시에 해당할 수 없는" in section


@pytest.mark.parametrize("phrase", ["우선 선발", "가산점", "소득 3구간 이하 우대"])
def test_prompt_marks_preference_wording_as_optional(phrase):
    assert phrase in load_prompt()


def test_prompt_handles_ranges_the_way_the_backend_can_judge():
    prompt = load_prompt()

    # 학년은 값만 비교되므로 사이 값을 채우고, 소득의 ~ 범위는 Backend가 읽지 못해 TEXT로 둔다.
    assert "`IN` [2, 3, 4]" in prompt
    assert "`0~9구간`" in _section("field와 값")


def test_prompt_follows_the_backend_department_rules():
    section = _section("field와 값")

    assert "IT융합대학 컴퓨터공학과" in section
    assert "기악과만 선발" in section


def test_prompt_does_not_turn_each_item_of_a_list_into_a_condition():
    # 12/6 60건: 첨부의 국가 목록이 항목마다 EQ 필수 조건으로 뽑혔다.
    section = _section("값으로 옮기지 않는 경우")

    assert "항목마다 조건을 만들지 않는다" in section
    for word in ("국가", "대학", "학과"):
        assert word in section


def test_prompt_says_nationality_is_not_a_residence_address():
    section = _section("field와 값")

    assert "국적·출신 국가는 주소지가 아니다" in section


def test_prompt_keeps_grade_and_gpa_as_value_conditions_next_to_other_qualifications():
    # "학적 + 다른 자격 → 구절 전체 TEXT"는 enrollmentStatus에만 쓴다.
    section = _section("field와 값")

    assert "위 규칙은 `enrollmentStatus`에만 쓴다" in section
    assert "`grade` / `EQ` / 2" in section
    assert "`previousSemesterGpa` / `GTE` / 3.5" in section


# ---------- v5·v6: 국적 ----------


def test_prompt_version_is_v6():
    assert PROMPT_VERSION == "v6"


def test_prompt_counts_the_field_names_it_lists():
    assert f"아래 {len(FIELDS)}개 이름 중 하나" in _section("출력")


def test_prompt_writes_nationality_only_as_eq_with_the_two_values():
    # Backend(ScholarshipConditionRules)는 nationalityType을 EQ와 두 값으로만 받는다.
    nationality = _subsection("국적")

    assert '연산자는 `EQ`, 값은 `"KOREAN"`과 `"FOREIGNER"` 둘뿐이다' in nationality
    assert "`IN`, `TEXT`, 다른 값은 쓰지 않는다" in nationality
    assert '`EQ` `"KOREAN"`' in nationality
    assert '`EQ` `"FOREIGNER"`' in nationality
    # 예전 규칙(국적은 항상 other + TEXT)이 남아 있으면 두 규칙이 부딪친다.
    assert "국적 조건은 `other` + `TEXT` + `null`" not in load_prompt()


def test_prompt_sends_unclear_nationality_to_other_text():
    nationality = _subsection("국적")

    for phrase in ("복수국적", "재외국민", "영주권자", "모두 대상", "특정 나라"):
        assert phrase in nationality
    assert "`other` + `TEXT`" in nationality
    # 값으로 옮기지 않는 경우의 "해당 field + TEXT"가 국적에는 해당하지 않는다고 국적 절에 적는다.
    assert '"값으로 옮기지 않는 경우"와 "우대·가점 항목"보다 앞선다' in nationality
    assert "`nationalityType`은 `TEXT`로 쓸 수 없으므로" in nationality


def test_prompt_does_not_turn_an_exclusion_of_foreigners_into_korean():
    nationality = _subsection("국적")

    assert "`외국인 제외`" in nationality
    assert '`EQ` `"KOREAN"`으로 뒤집지 않는다' in nationality


@pytest.mark.parametrize("who", ["가족", "학교", "근로지·부서 이름", "맡을 일", "서류 이름"])
def test_prompt_uses_nationality_only_for_the_applicant(who):
    # 0단계에서 본 함정: 다자녀 가정의 자녀 국적, 학교의 "국적", 근로지 이름, 외국인 응대 우대.
    nationality = _subsection("국적")

    assert "**지원자 본인**" in nationality
    assert who in nationality.split("**지원자 본인의 국적이 아니다**", 1)[1].split("\n- ", 1)[0]


def test_prompt_does_not_make_nationality_from_the_title_alone():
    # Backend와 정한 형식: 제목에만 '외국인'이 나오면 EQ를 만들지 않는다.
    nationality = _subsection("국적")

    assert "**지원 자격(신청 대상, 지원 대상, 선발 대상)을 적은 문장**" in nationality
    title_rule = nationality.split("**제목·사업 이름에만 나온다**", 1)[1]
    assert "공고 제목" in title_rule
    assert "그것만으로는 만들지 않는다" in title_rule
    assert "그 나라에서 본 외국인" in title_rule


def test_prompt_writes_a_nationality_preference_as_an_optional_value_condition():
    # 국적 우대는 nationalityType + EQ + required false(12/13 Backend와 정한 형식).
    nationality = _subsection("국적")

    assert "`EQ` + 값 + `required: false`" in nationality
    assert "우대 항목 가운데 국적만 값 조건으로 쓴다" in nationality
    # 후처리는 인용문에 우대 표지가 없는 국적 우대를 값 조건으로 두지 않는다.
    assert "`sourceQuote`에 우대라는 말이 들어 있어야 한다" in nationality


def test_prompt_keeps_the_note_attached_to_nationality_in_the_quote():
    # v5(12/13 실제 실행): "국적 부분만 인용"이라고 적었더니 모델이 "(복수국적자 지원 가능)"을
    # 잘라 내고 EQ로 냈다. 단서가 인용문에 있어야 후처리가 볼 수 있다.
    nationality = _subsection("국적")

    assert "**거기에 붙은 단서**" in nationality
    assert "단서를 잘라 내지 않는다: `대한민국 국적 보유자(복수국적자 지원 가능)`" in nationality
    assert "국적을 말하는 부분만 넣는다" not in load_prompt()


def test_prompt_uses_foreigner_only_for_foreign_students():
    # 사업 이름의 "외국인"(해외 기관이 본 외국인)을 FOREIGNER로 내면 한국 학생이 전원 부적격이 된다.
    nationality = _subsection("국적")

    assert '외국인 유학생만 지원할 수 있다 → `EQ` `"FOREIGNER"`' in nationality


def test_prompt_outside_the_nationality_section_changes_only_what_it_must():
    # v5는 국적 절 밖(학적 예시, 연산자 문장, 우대 절)에도 문구를 넣었고, 실제 실행에서 국적이 아닌
    # 조건이 달라졌다. v6는 그 문구를 v4로 되돌렸다. 절 밖에 남는 것은 field 표의 한 줄과
    # 주소지 절에서 국적 절을 가리키는 한 문장이다.
    prompt = load_prompt()
    outside = prompt.replace(_subsection("국적"), "")

    assert outside != prompt
    assert outside.count("nationalityType") == 1
    assert "| `nationalityType` | 지원자 본인의 국적 구분 |" in outside
    assert '국적 조건은 아래 "국적"을 따른다' in outside
    for phrase in ("KOREAN", "FOREIGNER", "국적 우대", "외국인만 지원할 수 있으므로"):
        assert phrase not in outside.replace(
            '`"KOREAN"`(내국인), `"FOREIGNER"`(외국인). `EQ`만 쓴다. 아래 "국적" 참고', ""
        )
    assert "학적·나이·학점은 조건을 따로 낸다" not in prompt


# ---------- v4: 신청 기간 구절 ----------


def test_schema_puts_the_period_quote_after_the_conditions_and_allows_null():
    schema = build_json_schema()

    # 모델은 스키마의 키 순서대로 쓴다. 조건을 다 쓴 뒤에 신청 기간 구절을 쓰게 한다.
    assert list(schema["properties"]) == ["conditions", "applicationPeriodQuote"]
    assert schema["required"] == ["conditions", "applicationPeriodQuote"]
    assert schema["properties"]["applicationPeriodQuote"] == {"type": ["string", "null"]}
    assert PERIOD_QUOTE_KEY == "applicationPeriodQuote"


def test_prompt_has_an_application_period_section_added_after_the_v3_text():
    prompt = load_prompt()
    section = _section("신청 기간")

    assert f"`{PERIOD_QUOTE_KEY}`" in section
    assert "그대로 복사" in section
    assert "`null`" in section
    # v3의 절은 그대로 두고 맨 끝에 덧붙였다.
    assert prompt.index("## 예시") < prompt.index("## 신청 기간")
    assert prompt.rstrip().endswith(section.rstrip())


@pytest.mark.parametrize(
    "phrase",
    ["서류 제출 기한", "결과 발표일", "근로 기간", "지급 기간", "다른 장학금의 신청 기간"],
)
def test_prompt_says_which_dates_are_not_the_application_period(phrase):
    assert phrase in _section("신청 기간")


def test_prompt_tells_the_model_not_to_compute_or_rewrite_dates():
    section = _section("신청 기간")

    assert "날짜를 계산하거나 다른 형식으로 고쳐 쓰지 않는다" in section
    assert "추측해서 채우지 않는다" in section


def test_prompt_keeps_the_application_period_out_of_the_conditions():
    assert "신청 기간" in _section("뽑지 않는 것")
    assert "`conditions`에 넣지 않는다" in _section("신청 기간")


def test_prompt_period_example_fits_the_schema_and_copies_its_input():
    section = _section("신청 기간")
    blocks = re.findall(r"```(?:json)?\n(.*?)\n```", section, flags=re.DOTALL)
    assert len(blocks) == 2
    example_input, example_output = blocks

    output = json.loads(example_output)
    assert list(output) == list(build_json_schema()["properties"])
    assert output["conditions"] == []
    # 예시의 구절은 예시 입력에서 글자 그대로 복사한 것이어야 한다.
    # 빈 문자열은 어떤 글에도 들어 있으므로 비어 있지 않은지부터 본다.
    quote = output[PERIOD_QUOTE_KEY]
    assert isinstance(quote, str)
    assert quote.strip()
    assert quote in example_input
