# Scholarship AI Service

장학금 공고 문서를 분석해 자격 조건을 구조화하는 AI 서버입니다. (FastAPI)

## 폴더 구조

```
src/
├── common/      환경변수 설정
├── service/     FastAPI 서버 (API, 문서 처리, 분류 모델 추론, 파이프라인)
└── training/    분류 모델 학습·평가
tests/           pytest 테스트
```

## 설치

Python 3.11 기준입니다.

```bash
# 가상환경 생성 및 활성화
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 의존성 설치 (실행용 + 개발용)
pip install -r requirements.txt -r requirements-dev.txt

# 환경변수 파일 생성 후 값 입력
cp .env.example .env            # macOS / Linux / Git Bash / PowerShell
copy .env.example .env          # Windows 명령 프롬프트(cmd)
```

환경변수 목록은 `.env.example`을 참고하세요.

## 서버 실행

```bash
python -m uvicorn src.service.main:app --reload --port 8000
```

- 상태 확인: http://localhost:8000/health → `{"status": "ok"}`
- API 문서: http://localhost:8000/docs

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/health` | 서버 상태 확인 |
| POST | `/api/ai/document-analyses` | 공고 문서 분석을 등록한다. 분석이 끝나기를 기다리지 않고 **202**와 `analysisId`를 바로 돌려준다 |
| GET | `/api/ai/document-analyses/{analysisId}` | 분석 상태와 결과를 돌려준다. 모르는 `analysisId`는 404 |

요청 예시(Backend가 보내는 형식)와 응답 예시는 `tests/fixtures/`에 있습니다.

```bash
# 분석 등록
curl -X POST http://localhost:8000/api/ai/document-analyses \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/document_analysis_request.json
# → {"analysisId":"doc-...","processingStatus":"QUEUED"}

# 결과 조회 (위에서 받은 analysisId 사용)
curl http://localhost:8000/api/ai/document-analyses/doc-...
```

- `processingStatus`: `QUEUED` → `RUNNING` → `COMPLETED` 또는 `FAILED`
- 진행 중이거나 `FAILED`이면 `requirementsComplete`와 `requirements`는 `null`입니다.
- 요청 후 100초 안에 분석이 끝나지 않으면 `COMPLETED`, `requirementsComplete: false`로 응답합니다.
- 조건 추출은 아직 연결되지 않아 결과는 항상 `requirementsComplete: false`, `requirements: []`입니다.

### 입력(본문과 첨부)

- 본문(`sourceText`)과 첨부(`documents[].objectKey`)를 출처별 텍스트로 읽습니다(`document_analysis/sources.py`). 첨부는 S3에서 임시 폴더로 받아 읽고, 끝나면 지웁니다.
- 지원 형식: `.pdf`(페이지 번호 1부터), `.hwp`, `.hwpx`. 지원하지 않는 형식, 텍스트 없는 PDF, 다운로드·파싱 실패는 그 첨부만 건너뛰고 서버 로그에 이유를 남깁니다. 첨부를 받고 읽는 데 30초를 넘기면 남은 첨부는 받지 않습니다.
- **본문이 없고 첨부도 하나도 읽지 못하면 `FAILED`** 입니다. 일부만 읽었으면 `COMPLETED`, `requirementsComplete: false`입니다.
- S3 버킷은 `S3_BUCKET_NAME`으로 정합니다. 코드는 AWS 키를 직접 넘기지 않습니다. 로컬은 `.env`의 키를, 서버는 인스턴스 IAM Role을 boto3가 자동으로 씁니다. 그래서 서버의 `.env`에는 AWS 키를 넣지 않습니다.
- `.env`는 `src/common/config.py`가 자기 위치에서 위로 올라가며 찾습니다. 실행 위치(작업 폴더)와 관계없이 레포 루트의 `.env`를 읽습니다.
- 분석 결과는 저장하기 전에 Backend 검증 규칙으로 조건을 하나씩 검사합니다(`contract_validator.py`). 규칙을 어긴 조건은 응답에서 빼고 `requirementsComplete: false`로 응답합니다. 뺀 조건은 서버 로그에 `field`, `operator`, 이유만 남습니다.
- 응답 형식은 Backend 검증 규칙과 맞춰져 있습니다. 필드를 추가하거나 타입을 바꾸면 Backend가 응답 전체를 버리므로, 스키마를 바꿀 때는 `tests/`의 계약 테스트를 함께 확인하세요.

### 실행할 때 지켜야 할 것

- **uvicorn 워커는 1개로 실행합니다** (`--workers` 옵션을 쓰지 않습니다). 분석 작업을 프로세스 메모리에 저장하기 때문에, 워커가 여러 개면 POST를 받은 프로세스와 GET을 받은 프로세스가 달라 404가 납니다.
- **서버를 재시작하면 진행 중이던 작업이 사라집니다.** 그 뒤의 조회는 404가 됩니다. `--reload`도 코드를 저장할 때마다 재시작하므로, Backend와 연동해 확인할 때는 `--reload` 없이 실행합니다.
- **끝난 작업(`COMPLETED`, `FAILED`)의 결과는 끝난 뒤 10분 동안만 보관합니다.** 그 뒤의 조회는 404입니다. 진행 중인 작업은 지우지 않습니다. Backend는 요청 후 2분 안에 결과를 읽습니다.
- 경로 끝에 `/`를 붙이지 않습니다 (`/api/ai/document-analyses/`는 리다이렉트됩니다).

## 테스트와 린트

```bash
python -m pytest                 # 테스트
python -m ruff check .           # 린트
python -m ruff format --check .  # 포맷 검사 (고치려면 --check 없이 실행)
```

설정은 `pyproject.toml`에 있습니다.

## 브랜치와 커밋 규칙

- 브랜치: `[타입]/[이슈번호]-[작업명]` (예: `feat/3-document-analyses-api`)
- 커밋 메시지·PR 제목: `[타입]: 설명` (예: `feat: 장학금 목록 조회 API 추가`)
- 타입: `feat`, `bug`, `docs`, `style`, `refactor`, `chore`, `hotfix`
- `main`, `develop`에 직접 커밋하지 않고 PR로 머지합니다.
