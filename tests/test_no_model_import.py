"""서버 기동과 요청 처리 중에 분류 모델(torch, transformers)을 import하지 않는지 확인한다.
mock 제공자일 때는 openai SDK와 색인(chromadb)도 import하지 않는다.

pytest 프로세스에는 다른 테스트가 import한 모듈이 섞일 수 있어서, 새 Python 프로세스에서 확인한다.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCRIPT = textwrap.dedent(
    """
    import sys
    import tempfile
    from pathlib import Path

    import boto3

    created = []
    real_client = boto3.client

    def recording_client(*args, **kwargs):
        created.append(args)
        return real_client(*args, **kwargs)

    boto3.client = recording_client

    import src.service.main as main
    from fastapi.testclient import TestClient

    from src.service.modules.document_analysis.analyzer import SourceAnalyzer
    from src.service.modules.document_analysis.sources import SourceLoader
    from tests.source_fakes import FakeStore, make_pdf

    URL = "/api/ai/document-analyses"

    def run(app, body):
        with TestClient(app) as client:
            response = client.post(URL, json=body)
            assert response.status_code == 202, response.text
            analysis_id = response.json()["analysisId"]
            assert client.app.state.analysis_jobs.wait(analysis_id, 10)
            return client.get(f"{URL}/{analysis_id}").json()

    # 1) 서버가 쓰는 모듈 수준 app: 기동과 본문만 있는 요청에서는 S3 client를 만들지 않는다
    body_only = {
        "scholarshipId": "1001",
        "scholarshipVersion": 2,
        "sourceText": "본문",
        "documents": [],
    }
    #    LLM_PROVIDER=mock이라 LLM을 부르지 않고 "조건 0개, 추출 미완료"로 끝난다
    result = run(main.app, body_only)
    assert result["processingStatus"] == "COMPLETED", result
    assert result["requirementsComplete"] is False, result
    assert result["requirements"] == [], result
    assert created == [], f"S3 client created: {created}"

    # 2) PDF 첨부를 실제로 읽는 요청(가짜 S3)
    with tempfile.TemporaryDirectory() as folder:
        pdf = make_pdf(Path(folder) / "a.pdf", ["Eligibility GPA 3.5"])
        store = FakeStore({"k/a.pdf": pdf})
        app = main.create_app(analyze=SourceAnalyzer(SourceLoader(lambda: store)))
        attachment = {"documentId": "1", "objectKey": "k/a.pdf"}
        with_pdf = dict(body_only, sourceText=None, documents=[attachment])
        result = run(app, with_pdf)
        assert result["processingStatus"] == "COMPLETED", result
        assert len(store.calls) == 1

    # mock 제공자에서는 openai SDK도 불러오지 않는다(SDK는 첫 실제 호출 때 import한다).
    loaded = [
        name
        for name in (
            "torch",
            "transformers",
            "src.service.modules.classification.classifier",
            "openai",
            "chromadb",
        )
        if name in sys.modules
    ]
    print("loaded:", loaded)
    sys.exit(1 if loaded else 0)
    """
)


def test_server_path_does_not_import_model_or_create_s3_client_early():
    env = dict(
        os.environ, PYTHON_DOTENV_DISABLED="1", PYTHONIOENCODING="utf-8", LLM_PROVIDER="mock"
    )
    env.pop("OPENAI_API_KEY", None)

    completed = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "loaded: []" in completed.stdout
