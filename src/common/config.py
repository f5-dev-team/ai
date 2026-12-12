import os
from dotenv import load_dotenv

load_dotenv()

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "ap-northeast-2")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")

# 조건 추출용 LLM. API 키(OPENAI_API_KEY)는 여기에 두지 않는다.
# openai SDK가 환경변수에서 직접 읽는다.
# LLM_PROVIDER: openai 또는 mock. 없으면 openai로 본다(키가 없으면 분석이 FAILED로 끝난다).
LLM_PROVIDER = os.getenv("LLM_PROVIDER")
LLM_MODEL = os.getenv("LLM_MODEL") or "gpt-5.4-mini"
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT") or "none"
# 조건 의견(condition-analyses)용 LLM. 비어 있으면 조건 추출과 같은 값을 쓴다.
CONDITION_LLM_MODEL = os.getenv("CONDITION_LLM_MODEL") or LLM_MODEL
CONDITION_LLM_REASONING_EFFORT = os.getenv("CONDITION_LLM_REASONING_EFFORT") or LLM_REASONING_EFFORT

# 공고 원문 색인(Chroma)을 저장할 폴더. 비어 있으면 색인을 만들지 않고,
# condition-analyses는 모든 요청에 404를 준다. 서버에서는 레포 폴더 밖의 경로를 쓴다.
CHROMA_DIR = os.getenv("CHROMA_DIR")
# 색인과 검색에 쓰는 임베딩 모델. 바꾸면 기존 색인은 검색되지 않으므로 재분석으로 다시 만든다.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "text-embedding-3-small"
