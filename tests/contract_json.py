"""계약 테스트용 JSON 도구."""

import json
from pathlib import Path
from typing import Any

FIXTURES_DIR = Path(__file__).parent / "fixtures"

# 신청 기간을 알 수 없을 때의 응답 키. 값이 없어도 키는 항상 나간다.
NO_PERIOD = {"applicationStartAt": None, "applicationEndAt": None, "applicationPeriodText": None}


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def assert_same_json(actual: Any, expected: Any, path: str = "$") -> None:
    """두 JSON 값이 타입까지 같은지 확인한다.

    파이썬의 ==는 3 == 3.0, 1 == True를 참으로 본다. Backend는 이 값들을 서로 다르게 다루므로
    값을 비교하기 전에 타입부터 비교한다.
    """
    assert type(actual) is type(expected), (
        f"{path}: 타입이 다름 ({type(actual).__name__} != {type(expected).__name__}), "
        f"actual={actual!r}, expected={expected!r}"
    )
    if isinstance(expected, dict):
        assert set(actual) == set(expected), (
            f"{path}: 키가 다름 (actual={sorted(actual)}, expected={sorted(expected)})"
        )
        for key, value in expected.items():
            assert_same_json(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), (
            f"{path}: 길이가 다름 ({len(actual)} != {len(expected)})"
        )
        for index, value in enumerate(expected):
            assert_same_json(actual[index], value, f"{path}[{index}]")
    else:
        assert actual == expected, f"{path}: 값이 다름 ({actual!r} != {expected!r})"
