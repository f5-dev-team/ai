"""조건의 표시 순서 등급(priority)을 규칙으로 정한다.

등급(12/9 팀 합의)
- 1: 대상 여부를 가르는 핵심 조건(국가유공자 자녀, 기초수급·차상위, 국적, 거주지 등)
- 2: 나머지 필수 조건
- 3: 우대·가점(required가 false)
- None: 정하지 못함

LLM에 맡기지 않는다. 같은 조건에는 항상 같은 등급이 나와야 화면의 순서가 실행마다 바뀌지 않는다.

Backend(dc8753f, AnalysisService.findEvidence)는 TEXT 조건의 priority만 정렬에 쓰고 판정에는
쓰지 않는다. 그래서 1등급은 좁게 잡는다. 놓쳐도 순서가 한 칸 밀릴 뿐이지만, 잘못 올리면 덜 중요한
조건이 맨 위에 보인다.

이 모듈은 순수 함수만 둔다. 로그를 남기지 않고 입력을 고치지 않는다.
"""

import re

from src.service.modules.document_analysis.exclusion_title import exclusion_title_text

# 우대 표지와 제외 표지는 후처리와 같은 정규식을 쓴다. 따로 두면 한쪽만 고쳐져 어긋난다.
from src.service.modules.document_analysis.postprocess import _EXCLUSION, _PREFERENCE
from src.service.modules.document_analysis.schemas import Requirement

CORE = 1
REQUIRED = 2
PREFERRED = 3

# 대상 집단을 가르는 말: 보훈, 가정 형편, 가족 구성, 국적·출신, 직업군 가족
_TARGET_GROUP = re.compile(
    r"국가\s*유공|독립\s*유공|유공자|보훈|순직"
    # "부정수급자"는 대상 집단이 아니라 제재 대상이다.
    r"|기초\s*생활|(?<!부정)수급자|수급권|차상위|저소득"
    r"|한부모|조손|다문화|다자녀|소년\s*[·ㆍ・]?\s*소녀\s*가장|자립\s*준비|보호\s*(?:종료|연장)"
    r"|북한\s*이탈|새터민|탈북"
    r"|장애"
    r"|국적|외국인|내국인|유학생|재외\s*국민"
    # "아산재단"의 가운데 두 글자가 걸리지 않게 앞 글자를 본다.
    r"|(?<![가-힣])산재|산업\s*재해|선원|농업인|어업인|농어업인"
)
# 대상을 정하는 말이 아니라 다른 것을 말하는 표지. 낱말이 있어도 1로 올리지 않는다.
# - 다른 장학금과의 관계: "타 장학금 수혜자", "중복 지급"
# - 지켜야 할 일: "이해관계 금지", "참석 필수"
# - 근로 시간 한도: "학기당 최대 800시간 근로 가능"
# - 선발 순서: "기초차상위->1분위->…"
# "학자금지원", "지원금지급"처럼 다른 낱말의 가운데가 걸리지 않게 뒤 글자를 본다.
_NOT_TARGET = re.compile(
    r"수혜|중복|이중\s*(?:수혜|지원|지급|수급)|금지(?![원급])|참석|\d\s*시간|->|→|⇒"
)
# 서류 이름. 후처리의 _DOCUMENT와 같은 낱말이다(tests/test_priority.py가 두 목록이 같은지 본다).
# 여기서는 "서류 이름이 있는가"만 필요하므로 낱말만 찾는다. _DOCUMENT는 이름 앞뒤 글자까지 잡으려고
# 반복 패턴을 두는데, 공백 없이 긴 구절에서는 검색 시간이 길이의 제곱으로 늘어난다.
DOCUMENT_NAMES = (
    "증명서",
    "확인서",
    "등본",
    "초본",
    "신청서",
    "동의서",
    "서약서",
    "추천서",
    "계획서",
    "소개서",
    "명세서",
    "통지서",
    "납부서",
    "원서",
    "학생증",
    "신분증",
    "등록증",
    "사본",
    "원본",
    "서류",
    "증빙",
    "양식",
    "서식",
)
_DOCUMENT_NAME = re.compile("|".join(DOCUMENT_NAMES))
# 본인 주소지 조건을 담는 field. 지역 장학회는 거주지가 대상 여부를 가른다.
_RESIDENCE_FIELD = "residenceAddress"


def assign_priority(requirement: Requirement) -> int | None:
    """조건 하나의 등급을 돌려준다. 조건의 required, field, 인용문, 설명만 본다."""
    if not requirement.required:
        return PREFERRED
    quote = requirement.source_quote or ""
    if not quote.strip():
        # 근거 구절이 없으면 핵심 조건인지 볼 수 없다.
        return None
    if _PREFERENCE.search(quote):
        # 필수로 남았지만 구절에 우대·가점 표지가 있다. 2인지 3인지 정하지 못한다.
        return None
    if _is_exclusion(requirement, quote) or _NOT_TARGET.search(quote):
        # 제외 조건은 "누가 대상인가"가 아니라 "누가 빠지는가"다. 낱말이 있어도 올리지 않는다.
        return REQUIRED
    if requirement.field == _RESIDENCE_FIELD:
        return CORE
    if _DOCUMENT_NAME.search(quote):
        # "수급자 증명서"처럼 서류를 말하는 구절의 낱말은 자격이 아닐 수 있다.
        return REQUIRED
    if _TARGET_GROUP.search(quote):
        return CORE
    return REQUIRED


def with_priority(requirement: Requirement) -> Requirement:
    """등급을 붙인 사본을 돌려준다. 이미 있던 값은 덮어쓴다."""
    return requirement.model_copy(update={"priority": assign_priority(requirement)})


def is_exclusion(requirement: Requirement) -> bool:
    """제외 조건인지. 중복 제거(extractor.py)가 제외 조건과 그렇지 않은 조건을 가를 때도 쓴다."""
    return _is_exclusion(requirement, requirement.source_quote or "")


def _is_exclusion(requirement: Requirement, quote: str) -> bool:
    # 제외 표지가 인용문 밖(목록의 제목)에 있으면 설명에만 드러난다: "…는 지원할 수 없다"
    return (
        _EXCLUSION.search(quote) is not None
        or _EXCLUSION.search(requirement.description) is not None
        # 후처리가 붙인 "지원 결격 사유: …" 모양의 설명. "결격", "제한"은 위 표지에 없다.
        or exclusion_title_text(requirement.description.partition(":")[0]) is not None
    )
