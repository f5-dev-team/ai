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
