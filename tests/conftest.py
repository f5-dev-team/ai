import pytest

from tests.fakes import WAIT_SECONDS, BlockingAnalysis, FakeClock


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
