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
| POST | `/api/ai/condition-analyses` | 공고의 `TEXT` 조건마다 의견(`MET`·`NOT_MET`·`NEEDS_REVIEW`), 이유, 원문 근거를 **200**으로 돌려준다. 색인이 없는 공고는 404, 조건을 하나도 처리하지 못하면 503 |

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

### 조건 추출 (LLM)

- 출처(본문, 첨부)마다 LLM을 한 번씩 불러 자격 조건을 뽑습니다(`document_analysis/extractor.py`). 호출은 최대 4개를 동시에 보냅니다. 20,000자를 넘는 출처만 나눠 보냅니다.
- LLM은 OpenAI Chat Completions의 구조화 출력(JSON 스키마 strict)을 씁니다. 프롬프트는 `document_analysis/prompts/condition_extraction.md`입니다.
- 뽑은 조건의 `sourceQuote`가 그 출처에 글자 그대로 있는지 확인하고(줄바꿈·연속 공백은 공백 하나로 맞춘 뒤 비교), 없으면 그 조건을 뺍니다. 본문 인용은 `sourceLocation: null`, 첨부 인용은 `documentId`와 페이지(PDF에서 한 페이지 안에 있을 때만)를 붙입니다.
- 값의 뜻을 바꾸지 않는 표기만 계약에 맞춥니다: 정수 field의 `3.0` → `3`, 소득 구간 이상/이하의 `"4"` → `4`, `TEXT` 조건에 붙은 값 → `null`. 학점 인용문에 `3. 5`처럼 갈라진 숫자가 보이면 값을 추측하지 않고 `TEXT`로 낮춥니다. `gpaScale`은 그 숫자가 인용문에 적혀 있을 때만 남기고(`4.50`과 `4.5`는 같은 수), 없으면 `null`로 둡니다.
- 후처리(`document_analysis/postprocess.py`): 대조를 통과한 조건을 규칙으로 한 번 더 거릅니다. LLM을 부르지 않습니다. 규칙은 두 단계입니다.
  - 조건별 규칙은 그 조건의 인용문·설명·값만 봅니다. 원문의 다른 자리는 보지 않습니다.
    - 뺍니다: 자격이 아닌 문장(제출 서류·서명·발급, 면접·심사·결과 안내, 근로 수칙, 지급 횟수), 근로 시간 운영 규칙(`1일 최대 8시간`, `주 20시간 이내 근로`), 아무도 걸러내지 않는 성별 조건(`남 또는 여`). 지원자가 일할 수 있어야 하는 시간(`주 18시간 이상 근로 가능`), 국적, `…만 신청 가능`처럼 대상을 한정하는 문장은 빼지 않습니다.
    - 값 조건을 `TEXT`로 낮춥니다(`required`는 그대로): 제외 문장(`…는 선발 제외`), 다른 자격이 붙은 학적(`재학 중인 장애학생`), `…과만 선발`, `0~9구간` 같은 소득 범위, 절차 표현이 섞인 구절, `또는`·`혹은`·`거나`로 끝나는 구절(이어지는 갈래가 인용문 밖에 있음).
    - 우대·우선 선발·가산점·배점은 `TEXT` + `required: false`로 바꿉니다. 예외가 하나 있습니다. 모델이 필수 값 조건으로 뽑았고 우대 표현이 인용문에만 있으면(인용문 `소득 3구간 이하 우대`, 설명 `소득 3구간 이하`) `TEXT`로만 낮추고 `required: true`는 그대로 둡니다. 필수인지 우대인지 코드로 가를 수 없어 판정에서 빼지 않고 확인 필요로 남깁니다.
    - `2~4학년`이 `IN [2, 4]`로 나오면 `[2, 3, 4]`로 채웁니다.
  - 공고 단위 규칙은 한 공고의 조건 전체를 함께 봅니다. 그래서 같은 조건이라도 함께 뽑힌 조건에 따라 결과가 달라집니다. 같은 field의 필수 값 조건(`TEXT`가 아닌 조건)을 함께 보고, 아래에 해당하면 그 field의 필수 값 조건을 모두 `TEXT`로 낮춥니다(`required`와 인용문은 그대로).
    - 함께 만족하는 값이 없습니다(`grade IN [1, 2]`와 `grade GTE 3`, 값이 다른 `EQ` 둘). Backend는 필수 조건을 AND로 묶으므로 그대로 두면 모든 학생이 부적격이 됩니다. 모든 field에서 봅니다.
    - 값이 서로 다릅니다(`grade GTE 3`과 `grade GTE 1`). 일반대·전문대처럼 대상 집단에 따라 갈린 기준이 조건 여러 개로 나뉜 경우입니다. 학년에서만 봅니다.
    - 낮추는 조건 가운데 같은 출처의 `EQ` 값이 5종 이상이면 목록으로 보고 조건 하나로 합칩니다(거주지·학과·학년·학적·성별만). 그 밖의 field는 조건과 인용문을 각각 남깁니다.
    - 값이 같은 조건은 건드리지 않습니다(중복 제거가 처리). 대상 집단별 기준 가운데 한쪽만 값 조건으로 뽑힌 경우(조건이 하나뿐)는 이 규칙으로 잡지 못합니다.
    - 값의 형식이 계약에 맞지 않는 조건(`age LTE "39"`처럼 숫자 자리에 글자)은 판단에 넣지 않고 그대로 둡니다. 그 조건은 계약 검증이 빼고 `requirementsComplete`를 `false`로 만듭니다.
  - 수급·차상위가 조건 여러 개로 나뉘어 뽑힌 경우는 후처리로 합치지 않습니다. 프롬프트 규칙(나열은 조건 하나로)에만 맡깁니다.
- 국적 조건(`nationalityType`): 지원 자격 문장에 내국인만 또는 외국인만 지원할 수 있다고 분명히 적혀 있을 때 `EQ` + `"KOREAN"`/`"FOREIGNER"`로 냅니다. Backend가 학생의 국적 구분과 비교해 자동 판정합니다.
  - Backend는 이 field를 `EQ`와 두 값으로만 받습니다. `TEXT`나 `IN`으로 나가면 조건 하나가 아니라 그 공고의 응답 전체가 버려집니다. 그래서 LLM이 다른 모양으로 냈거나 후처리가 값 조건을 낮출 때는 field를 `other`로 바꿔 `other` + `TEXT`로 내보냅니다(`tests/test_nationality_condition.py`가 경로마다 확인).
  - 값 조건으로 내지 않는 경우(`other` + `TEXT`): 복수국적·재외국민처럼 두 값으로 가를 수 없는 단서, 내국인과 외국인이 모두 대상, 특정 나라 국적, `외국인 제외` 같은 제외 문장. 가족·학교·근로지의 국적이나 제목에만 나오는 낱말로는 국적 조건을 만들지 않습니다.
  - 국적 우대는 `EQ` + `required: false`로 냅니다(다른 우대는 `TEXT`). Backend는 우대 조건을 판정에 넣지 않습니다. 인용문에 우대 표현이 없으면 값 조건으로 두지 않습니다.
  - 모델이 규칙을 어겨도 틀린 값 조건이 나가지 않게 코드로 한 번 더 낮춥니다(`other` + `TEXT`).
    - 인용문이나 설명에 복수국적·재외국민·재외동포·영주권 같은 말이 있는 경우.
    - 원문에서 인용문 바로 뒤에 그런 단서가 붙어 있는 경우(`대한민국 국적 보유자`만 인용했는데 원문은 `…(복수국적자 지원 가능)`). 후처리 가운데 이 규칙만 원문의 인용문 주변을 봅니다(`document_analysis/quote_tail.py`. 바로 뒤 괄호, 같은 줄의 `※`·`단,`, 다음 줄의 단서까지).
    - 인용문 바로 뒤의 첫 마디에 제외 표지가 있는 경우(`외국인`만 인용했는데 원문은 `외국인 유학생 제외`). 괄호·`※`·쉼표 뒤의 단서는 다른 조건을 좁히는 것이라 보지 않습니다.
    - 인용문 바로 뒤가 다른 집단으로 이어지는 경우(`내국인 학생` 뒤에 `및 외국인 유학생`).
    - 필수 `FOREIGNER`인데 `외국인 유학생`이 아닌 경우(`외국인 대학생을 위한 ○○ 장학금` 같은 사업 이름). 해외 기관의 공고면 한국 학생이 대상이라, 그대로 두면 한국 학생이 모두 부적격이 됩니다.
  - 필수 `KOREAN`과 `FOREIGNER`가 한 공고에 함께 나오면 둘 다 낮춥니다. 모델이 한쪽을 `IN`으로 내도 값마다 `EQ`로 펴서 같이 보고, 한쪽이 위 규칙으로 먼저 낮춰져도 남은 쪽을 낮춥니다.
  - 본문과 첨부에서 같은 값이 나오면 한 출처의 것만 남깁니다(학년·학적·성별과 같은 규칙).
- `requirementsComplete`는 첨부를 모두 읽었고, 모든 LLM 호출이 성공했고, 검증·대조에서 빠진 조건이 없을 때만 `true`입니다. 후처리가 뺀 문장은 자격 조건이 아니고 합친 조건은 하나로 남으므로 `false`로 만들지 않습니다.
- 시간: 호출 하나는 최대 40초입니다. 분석 시작 뒤 80초가 지나면 새 호출을 하지 않고 그때까지의 조건으로 끝냅니다(`requirementsComplete: false`).
- 오류: 429·5xx·연결 오류는 한 번만 다시 시도합니다. 그래도 실패하면 그 출처만 빠집니다. **시도한 호출이 모두 실패하면 `FAILED`** 입니다.
- 환경변수

| 이름 | 값 |
|---|---|
| `OPENAI_API_KEY` | OpenAI API 키. 코드로 넘기지 않고 SDK가 환경변수에서 읽습니다 |
| `LLM_PROVIDER` | `openai` 또는 `mock`. 없으면 `openai`. 키가 없거나 모르는 값이면 분석이 `FAILED`로 끝납니다 |
| `LLM_MODEL` | 기본 `gpt-5.4-mini` |
| `LLM_REASONING_EFFORT` | 기본 `none` |
| `CONDITION_LLM_MODEL` | 조건 의견(`condition-analyses`)용 모델. 없으면 `LLM_MODEL`을 씁니다. 권장 `gpt-5.4` |
| `CONDITION_LLM_REASONING_EFFORT` | 조건 의견용 추론 강도. 없으면 `LLM_REASONING_EFFORT`를 씁니다 |
| `CONDITION_DAILY_LLM_CALL_LIMIT` | 조건 의견이 하루에 부를 수 있는 LLM 호출 수. 기본 `1000`. 서버 메모리에서 세고 한국 시간 자정에 다시 셉니다(재시작해도 0부터). 상한에 닿으면 남은 조건은 LLM을 부르지 않고 `NEEDS_REVIEW`와 안내 문장으로 **200** 응답합니다. 캐시에 있는 답은 그대로 줍니다 |
| `CHROMA_DIR` | 공고 원문 색인을 저장할 폴더. 없으면 색인을 만들지 않고 `condition-analyses`는 404를 줍니다 |
| `EMBEDDING_MODEL` | 색인과 검색에 쓰는 임베딩 모델. 기본 `text-embedding-3-small`. 벡터 차원이 같은 모델로 바꾸면 재분석으로 색인을 다시 만듭니다. 차원이 다른 모델로 바꾸면 기존 폴더에는 넣을 수 없어 재분석이 실패하므로, `CHROMA_DIR`을 새 폴더로 바꾼 뒤 모든 공고를 재분석합니다 |

- **`LLM_PROVIDER=mock`은 LLM을 부르지 않습니다.** 조건은 항상 0개이고 `requirementsComplete: false`입니다. 기동할 때 WARNING이 한 줄 남습니다. Backend는 이 응답도 "분석 완료"로 기록하고 같은 공고를 다시 분석하지 않으므로, mock 서버를 운영 Backend에 연결하면 안 됩니다.
- 서버 로그에는 호출별 시간, 입력·출력 토큰 수, 뽑은 조건 수, 빠진 조건 수와 이유, 후처리가 뺀 수(`noiseDropped`), 규칙별 적용 수(`refined`), 공고 단위 규칙으로 합쳐져 줄어든 수(`merged`)가 남습니다. 공고 본문, 인용문, API 키는 남기지 않습니다.
- 테스트는 가짜 LLM만 쓰고 실제 API를 부르지 않습니다(`tests/conftest.py`가 `LLM_PROVIDER=mock`으로 고정합니다).

### 신청 기간

- 응답의 `applicationStartAt`, `applicationEndAt`, `applicationPeriodText`는 공고에 적힌 신청 기간입니다. LLM은 구절만 고르고, 그 구절이 출처에 글자 그대로 있을 때 코드가 날짜를 읽습니다(`document_analysis/period.py`).
- 신청·접수·모집·지원·추천 항목(예: `신청기간:`)에 적힌 구절만 씁니다(`document_analysis/period_label.py`). 서류 보완 마감처럼 다른 항목의 날짜는 쓰지 않습니다.
- 그런 구절을 찾지 못하면 세 값 모두 `null`입니다. 구절은 찾았지만 날짜를 읽지 못하면 `applicationPeriodText`만 채우고, 마감일만 적혀 있으면 `applicationStartAt`은 `null`입니다.
- 연도가 없는 날짜는 요청의 `publishedDate`(게시일)로 연도를 정합니다. 신청 기간은 `requirementsComplete`에 영향을 주지 않습니다.

```json
{
  "applicationStartAt": "2026-11-24",
  "applicationEndAt": "2026-12-08",
  "applicationPeriodText": "2026. 11. 24.(화) 09:00 ~ 12. 8.(화) 18:00"
}
```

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
