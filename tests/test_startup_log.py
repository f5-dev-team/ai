"""서버가 뜰 때 색인 상태를 알리는 로그가 실제로 출력되는지 확인한다.

색인은 앱을 조립하기 전에 열린다. 로그 설정이 그보다 늦으면 그때의 INFO 로그가 버려진다.
pytest 안에서는 caplog가 로거에 직접 붙어 이 문제가 보이지 않으므로, 새 Python 프로세스에서
서버가 쓰는 모듈(src.service.main)을 import하고 표준 오류에 찍힌 글을 본다.
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SETUP_LOGGER = "src.service.modules.condition_analysis.setup"


def startup_log(**variables: str) -> str:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("OPENAI_API_KEY", "CHROMA_DIR", "EMBEDDING_MODEL", "LLM_PROVIDER")
    }
    env.update(variables, PYTHON_DOTENV_DISABLED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    completed = subprocess.run(
        [sys.executable, "-c", "import src.service.main"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stderr


def test_startup_log_says_the_index_is_ready(tmp_path: Path):
    log = startup_log(CHROMA_DIR=str(tmp_path / "chroma"), LLM_PROVIDER="openai")

    assert (
        f" INFO {SETUP_LOGGER} 공고 원문 색인 준비 chunks=0 embeddingModel=text-embedding-3-small"
    ) in log


def test_startup_log_says_when_no_index_is_made():
    log = startup_log(CHROMA_DIR="", LLM_PROVIDER="openai")

    assert f" INFO {SETUP_LOGGER} CHROMA_DIR이 비어 있어 공고 원문 색인을 만들지 않습니다" in log


def test_startup_log_warns_when_the_provider_is_not_openai(tmp_path: Path):
    log = startup_log(CHROMA_DIR=str(tmp_path / "chroma"), LLM_PROVIDER="mock")

    assert (
        f" WARNING {SETUP_LOGGER} LLM_PROVIDER가 openai가 아니어서 공고 원문 색인을 만들지 않습니다"
    ) in log
    assert not (tmp_path / "chroma").exists()
