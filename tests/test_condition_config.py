"""조건 의견용 설정: LLM은 값이 없으면 조건 추출용 설정을 쓰고, 하루 호출 상한은 기본 1000이다.

config는 import할 때 환경변수를 읽는다. 새 Python 프로세스에서 확인한다.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    "from src.common import config; "
    "print(config.CONDITION_LLM_MODEL, config.CONDITION_LLM_REASONING_EFFORT)"
)
LIMIT_SCRIPT = "from src.common import config; print(config.CONDITION_DAILY_LLM_CALL_LIMIT)"
NAMES = (
    "LLM_MODEL",
    "LLM_REASONING_EFFORT",
    "CONDITION_LLM_MODEL",
    "CONDITION_LLM_REASONING_EFFORT",
    "CONDITION_DAILY_LLM_CALL_LIMIT",
)


def read_config(script: str = SCRIPT, /, **variables: str) -> str:
    env = {key: value for key, value in os.environ.items() if key not in NAMES}
    env.update(variables, PYTHON_DOTENV_DISABLED="1")
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip()


@pytest.mark.parametrize(
    ("variables", "expected"),
    [
        # 아무것도 없으면 조건 추출의 기본값
        ({}, "gpt-5.4-mini none"),
        # 조건 추출용만 있으면 그 값을 따라간다
        ({"LLM_MODEL": "model-a", "LLM_REASONING_EFFORT": "low"}, "model-a low"),
        # 조건 의견용을 따로 정하면 그 값을 쓴다
        (
            {
                "LLM_MODEL": "model-a",
                "LLM_REASONING_EFFORT": "low",
                "CONDITION_LLM_MODEL": "model-b",
                "CONDITION_LLM_REASONING_EFFORT": "medium",
            },
            "model-b medium",
        ),
        # 하나만 정할 수도 있다
        ({"LLM_MODEL": "model-a", "CONDITION_LLM_MODEL": "model-b"}, "model-b none"),
        # 빈 값은 없는 것으로 본다(.env.example의 기본 모양)
        (
            {
                "LLM_MODEL": "model-a",
                "CONDITION_LLM_MODEL": "",
                "CONDITION_LLM_REASONING_EFFORT": "",
            },
            "model-a none",
        ),
    ],
)
def test_condition_llm_settings_fall_back_to_the_extraction_settings(variables, expected):
    assert read_config(**variables) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # 없거나 비어 있으면 기본값
        (None, "1000"),
        ("", "1000"),
        ("250", "250"),
        (" 30 ", "30"),
        # 0은 "LLM을 부르지 않는다"는 뜻으로 그대로 받는다
        ("0", "0"),
        # 음수와 정수가 아닌 값은 기본값
        ("-5", "1000"),
        ("abc", "1000"),
        ("1,000", "1000"),
        ("2.5", "1000"),
    ],
)
def test_daily_call_limit_is_a_non_negative_integer_or_the_default(value, expected):
    variables = {} if value is None else {"CONDITION_DAILY_LLM_CALL_LIMIT": value}

    assert read_config(LIMIT_SCRIPT, **variables) == expected
