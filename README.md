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
