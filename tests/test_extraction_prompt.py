"""프롬프트 파일과 구조화 출력 스키마가 Backend 계약의 이름과 어긋나지 않는지 확인한다."""

import re

import pytest

from src.service.modules.document_analysis.contract_validator import FIELDS, OPERATORS
from src.service.modules.document_analysis.extractor import (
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
    ["ENROLLED", "ON_LEAVE", "GRADUATED", "OTHER", "MALE", "FEMALE"],
)
def test_prompt_lists_the_fixed_string_values(value):
    assert f'"{value}"' in load_prompt()


def _section(title: str) -> str:
    """프롬프트에서 `## 제목` 절의 본문만 꺼낸다."""
    _, _, rest = load_prompt().partition(f"## {title}\n")
    assert rest, f"절이 없음: {title}"
    return rest.split("\n## ", 1)[0]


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
