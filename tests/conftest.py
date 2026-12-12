import os

# 테스트가 개발자 컴퓨터의 .env(AWS 키, 버킷 이름, LLM 키)를 읽지 않게 한다.
# src를 import하기 전에 설정해야 한다.
os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
# 테스트는 실제 LLM API를 부르지 않는다. 셸에 값이 있어도 mock으로 고정하고 키를 지운다.
os.environ["LLM_PROVIDER"] = "mock"
os.environ.pop("OPENAI_API_KEY", None)
# 셸에 서버용 색인 폴더가 잡혀 있어도 테스트는 그 폴더를 보지 않는다.
# 색인 테스트는 임시 폴더를 쓴다.
os.environ.pop("CHROMA_DIR", None)

import pytest  # noqa: E402

from tests.fakes import WAIT_SECONDS, BlockingAnalysis, FakeClock  # noqa: E402


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def blocking_analysis():
    analysis = BlockingAnalysis()
    yield analysis
    # 테스트가 실패해도 여기는 실행된다. 멈춰 둔 분석을 풀어 스레드가 남지 않게 한다.
    analysis.release.set()
    if analysis.started.is_set():
        assert analysis.finished.wait(WAIT_SECONDS), "가짜 분석이 끝나지 않았습니다"
