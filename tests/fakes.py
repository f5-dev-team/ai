"""테스트용 가짜 시계와 가짜 분석 함수."""

import threading

from src.service.modules.document_analysis.analyzer import AnalysisOutput

# 테스트가 신호를 기다리는 최대 시간(초). 넘으면 그 자리에서 실패한다.
WAIT_SECONDS = 5


class FakeClock:
    """테스트가 직접 시간을 넘기는 시계."""

    def __init__(self, start: float = 1000.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class BlockingAnalysis:
    """테스트가 풀어줄 때까지 멈춰 있는 가짜 분석 함수.

    started: 분석 함수 안으로 들어왔다는 신호
    release: 테스트가 켜면 분석이 진행된다
    finished: 분석 함수에서 나갔다는 신호
    """

    def __init__(self, output: AnalysisOutput | None = None) -> None:
        self.output = output or AnalysisOutput(requirements_complete=False, requirements=[])
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.calls = 0

    def __call__(self, request: object) -> AnalysisOutput:
        self.calls += 1
        self.started.set()
        try:
            # 테스트가 풀어주지 않아도 스레드가 영원히 남지 않게 한도를 둔다.
            if not self.release.wait(timeout=10):
                raise TimeoutError("테스트가 가짜 분석을 풀어주지 않았습니다")
            return self.output
        finally:
            self.finished.set()
