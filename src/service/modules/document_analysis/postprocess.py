"""LLM이 뽑은 조건을 코드로 한 번 더 거른다(프롬프트 규칙을 모델이 어겼을 때의 안전망).

하는 일은 세 종류다.
- 낮춤: 자동 판정되는 값 조건을 TEXT로 바꾼다. Backend에서는 확인 필요가 된다. 틀려도 확인 필요라
  넓게 잡는다.
- 뺌: 자격 조건이 아닌 문장(제출 서류, 절차, 근로 시간 운영)과 아무도 걸러내지 않는 조각(양식 칸
  이름, 연도·학기만 있는 괄호, "전공 무관")을 뺀다. 진짜 자격을 빼면 그 조건이
  판정에서 사라지므로 좁게 잡는다.
- 필수 → 우대: required를 false로 바꾼다. 같은 이유로 좁게 잡는다.

Backend 근거(06e1ce8)
- enrollmentStatus, gender, grade의 값 조건은 인용문을 보지 않고 값만 비교한다
  (AnalysisResultEvaluator.compareExact).
- 계약에는 부정 operator가 없다.
- nationalityType은 EQ와 KOREAN·FOREIGNER 두 값으로만 받는다(f02be72, ScholarshipConditionRules).
  TEXT로 보내면 응답 전체가 버려진다. 그래서 국적 값 조건을 낮출 때는 field도 other로 바꾼다
  (_text_changes). 낮추는 코드는 모두 이 함수를 거친다.
- 국적 값 조건은 12/13 실제 실행에서 모델이 프롬프트를 어긴 모양(복수국적 단서를 잘라 낸 인용문,
  사업 이름의 "외국인", 우대가 아닌 문장의 우대)과, 인용문 바로 뒤에 잘려 나간 제외 표지·다른 집단
  ("외국인| 유학생 제외", "내국인 학생| 및 외국인 유학생")을 따로 낮춘다(_nationality_rule). 필수
  FOREIGNER가 잘못 붙으면 한국 학생 전원이 부적격이 되므로 넓게 잡는다.
- 인용문이 수급·차상위 한 낱말인 TEXT 조건은 자동 판정된다(IncomeRule.SPECIAL_TARGET).
  나열에서 한 낱말만 뽑힌 조건을 합치는 규칙은 두지 않는다. 인용문이 원문의 어느 자리에서
  나왔는지 모르면 다른 자리의 나열과 잘못 합칠 수 있다. 프롬프트 규칙에만 맡긴다.

이 모듈은 순수 함수만 둔다. 로그를 남기지 않고 입력을 고치지 않는다.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

from src.service.modules.document_analysis.contract_validator import (
    NATIONALITY_FIELD,
    NATIONALITY_VALUES,
    OTHER_FIELD,
    has_valid_expected_value,
)
from src.service.modules.document_analysis.quote_tail import first_clause
from src.service.modules.document_analysis.schemas import Requirement


class Rule(StrEnum):
    # 뺌
    PROCEDURE = "procedure"
    GENDER_ALL = "gender_all"
    WORK_HOURS = "work_hours"
    # 인용문 전체가 "전공 무관"·"전 학년"뿐이다(학과·학년 TEXT)
    NO_RESTRICTION = "no_restriction"
    # 인용문 전체가 연도·학기·기준뿐이다: "(2026년 2학기)", "2027년 기준"
    PERIOD_ONLY = "period_only"
    # 인용문 전체가 신청서 양식의 칸 이름뿐이다: "성 별", "소득 분위 (2026년 2학기)"
    FORM_LABEL = "form_label"
    # 낮춤(값 조건 → TEXT)
    PROCEDURE_MIXED = "procedure_mixed"
    EXCLUSION = "exclusion"
    ENROLLMENT_QUALIFIER = "enrollment_qualifier"
    DEPARTMENT_ONLY = "department_only"
    PREFERENCE_MIXED = "preference_mixed"
    INCOME_RANGE = "income_range"
    NOT_VOLUNTEER = "not_volunteer"
    TRAILING_OR = "trailing_or"
    # 국적 값 조건 → other + TEXT
    NATIONALITY_AMBIGUOUS = "nationality_ambiguous"
    NATIONALITY_PREFERENCE_UNMARKED = "nationality_preference_unmarked"
    FOREIGNER_NOT_STUDENT = "foreigner_not_student"
    NATIONALITY_EXCLUDED_AFTER = "nationality_excluded_after"
    NATIONALITY_OTHER_GROUP_AFTER = "nationality_other_group_after"
    # 필수 → 우대
    PREFERENCE = "preference"
    # 표기만
    GRADE_RANGE = "grade_range"
    EXCLUSION_DESCRIPTION = "exclusion_description"
    # 제외 제목 아래의 항목(설명에 제목을 붙이고, 값 조건이면 TEXT로 낮춘다)
    EXCLUSION_TITLE = "exclusion_title"
    # 공고 단위(조건 여러 개를 함께 본다)
    CONFLICTING_VALUES = "conflicting_values"
    DIFFERENT_VALUES = "different_values"
    VALUE_LIST = "value_list"


@dataclass(frozen=True)
class Refined:
    # 뺀 조건이면 None
    requirement: Requirement | None
    # 적용된 규칙 이름. 아무것도 걸리지 않았으면 비어 있다.
    rules: tuple[Rule, ...] = ()


@dataclass(frozen=True)
class GroupRefined:
    requirements: list[Requirement]
    # 입력 조건과 같은 순서. 그 조건에 걸린 공고 단위 규칙(없으면 None)
    applied: tuple[Rule | None, ...]


# 필수 값 조건의 값이 서로 다르기만 해도 낮추는 field(함께 만족하는 값이 있어도 낮춘다).
# 학년 기준이 조건마다 다르면 대상 집단(일반대·전문대, 학제)에 따라 기준이 갈린 문장이 조건
# 여러 개로 나뉜 것이다. AND로 묶이면 좁은 쪽이 다른 집단의 대상자를 떨어뜨린다.
_DIFFERENT_VALUE_FIELDS = frozenset({"grade"})
# 한 출처에서 값이 이만큼 나열되면 목록(국가·학교·학과 표)으로 보고 조건 하나로 합친다.
VALUE_LIST_MIN = 5
# 목록으로 합치는 field. 학생이 값을 하나만 갖고, 긴 목록이 표로 나오는 것들이다.
# 그 밖의 field는 낮추기만 하고 조건과 인용문을 각각 남긴다.
_VALUE_LIST_FIELDS = frozenset(
    {"residenceAddress", "department", "grade", "enrollmentStatus", "gender"}
)


_TRAILING = re.compile(r"[\s.。;:,)\]】〕]+$")

# 절차 행위로 끝나는 문장: "…제출", "…제출하여야 합니다", "…신청 가능", "…개별 통보 예정"
_PROCEDURE_TAIL = re.compile(
    r"(?:제출|발급|서명|날인|첨부|작성|접수|신청|참석|실시|진행|발표|통보|안내|공지|문의|준수"
    r"|지급|입금|반납|환수)"
    r"[\s하해할함합됩되됨여야시기바랍람니다한것임요망필수예정가능음을]*$"
)
# 안내 항목의 제목으로 시작하는 문장: "제출 서류: …", "선발 결과 …"
_PROCEDURE_HEAD = re.compile(
    r"^(?:제출\s*서류|구비\s*서류|신청\s*(?:방법|기간|절차)|접수\s*(?:방법|기간|처)"
    r"|선발\s*(?:결과|절차|일정|인원)|합격자\s*발표|문의처?|유의\s*사항"
    r"|지급\s*(?:방법|시기|횟수|일|액)|장학\s*금액)\s*[:：]?"
)
# 근로 수칙
_CONDUCT = re.compile(r"금지|환수|출근부|근로\s*일지|근로\s*수칙|무단\s*결근|근무\s*태도")
# 서류 이름. "재학증명서", "소득분위 확인서", "외국인등록증"의 재학·소득분위·외국인은 자격을
# 말하는 것이 아니다.
_DOCUMENT = re.compile(
    r"(?:(?:소득\s*(?:분위|구간)|학자금\s*지원\s*구간|주민등록|가족\s*관계|재학|휴학|성적|졸업"
    r"|수급자?|차상위\s*(?:계층)?|장애인?|건강\s*보험료?|추천|통장|외국인)\s*)?"
    r"[^\s,()]*(?:증명서|확인서|등본|초본|신청서|동의서|서약서|추천서|계획서|소개서|명세서|통지서"
    r"|납부서|원서|학생증|신분증|등록증|사본|원본|서류|증빙|양식|서식)[^\s,()]*"
)
# 자격을 말하는 표지. 하나라도 있으면 절차 문장으로 보지 않는다(뺌은 좁게).
_QUALIFICATION = re.compile(
    r"이상|이하|미만|초과|이내|[인한된는은]\s*자(?![가-힣])|(?<=[가-힣])학생|신입생|편입생|복학생"
    r"|본교|재적|재학|휴학|졸업|수료|학년|평점|학점|성적|구간|분위|수급|차상위|저소득|거주"
    r"|주민등록|주소|추천|국가장학금|한국장학재단|만\s*\d+\s*세|학과(?!장)|전공|소득|가구|가정|자녀"
    r"|장애|보훈|유공|다문화|수혜|중복|이중|제외|불가|없"
    # 국적, 그리고 "대한민국 국적자만 신청 가능"처럼 "…만 신청·지원 가능"으로 대상을 한정하는 말.
    # "온라인으로만 신청 가능", "홈페이지에서만", "12일까지만"은 방법·장소·기한이라 뺀다.
    r"|국적|내국인|외국인|(?<![로서지])만\s*(?:신청|지원)(?:이|가)?\s*(?:가능|할\s*수)"
    # 수혜·선발 자격을 잃은 사람을 가르는 말: "영구탈락자", "탈락한 자가 … 신청 가능"
    r"|탈락"
)
# 값 조건에 섞인 절차 표지
_PROCEDURE_ACTION = re.compile(r"제출|발급|서명|날인|첨부|면접")

# 근로·근무 시간: "주 18시간 근로", "근로 시간은 주 20시간 이내"
_WORK_HOURS = re.compile(
    r"(?:근로|근무)[^.]{0,20}\d+\s*시간|\d+\s*시간[^.]{0,20}(?:근로|근무)|(?:근로|근무)\s*시간"
)
_WORK = re.compile(r"근로|근무")
_PERSON_TAIL = re.compile(r"(?:자|학생)$")
# 지원자가 그만큼 일할 수 있어야 한다는 말: "주 18시간 이상 근로 가능", "근로 배정 가능자",
# "근무할 수 있는"
_WORK_AVAILABLE = re.compile(
    r"(?:근로|근무)(?:\s*배정)?(?:가|이)?\s*가능|(?:근로|근무)\s*할\s*수\s*있"
)
# 일하는 시간의 상한이나 기간별 시간을 정하는 말. 운영 규칙이다: "1일 최대 8시간",
# "주 20시간 이내", "월 80시간". "월 40시간 이상"은 지원자가 채워야 하는 시간이라 뺀다.
_WORK_LIMIT = re.compile(
    r"최대|\d+\s*시간\s*(?:이내|이하|미만|까지|한도)"
    r"|(?<![가-힣])(?:1\s*일|일|매일|월|매월|학기당)\s*\d+\s*시간(?!\s*이상)"
)

_GENDER_ALL_QUOTE = re.compile(
    r"남\s*(?:성|자)?\s*(?:또는|혹은|및|[,/·ㆍ])\s*여|남\s*녀\s*(?:무관|불문|모두|공통)"
    r"|성별\s*(?:무관|불문|제한\s*없)"
)

# 인용문 전체가 아래 모양뿐인 TEXT 조건은 아무도 걸러내지 않는 조각이라 뺀다. 프롬프트의
# "뽑지 않는 것"(표 머리글과 양식 칸 이름, "학년 무관")을 모델이 어긴 경우다. 인용문 안에 다른
# 글이 있으면 걸리지 않는다("전공 무관(단, 의예과 제외)", "2027년 기준 2~3학년").
# 진짜 자격을 빼면 판정에서 사라지므로 전체 일치로만 본다.
_WRAP_OPEN = r"[\s(（\[【〔「*※·ㆍ\-]*"
_WRAP_CLOSE = r"[\s)）\]】〕」.。,，:：]*"
# 연도·학기·기준. "3학년"이 걸리지 않도록 연도는 네 자리, 학기는 1·2만 본다.
_PERIOD_CORE = r"(?:(?:\d{4}\s*(?:년|학년)\s*도?\s*(?:[12]\s*학기)?|[12]\s*학기)\s*(?:기준|현재)?)"
_PERIOD_ONLY_QUOTE = re.compile(rf"{_WRAP_OPEN}{_PERIOD_CORE}{_WRAP_CLOSE}")
_NO_RESTRICTION_QUOTE = re.compile(
    rf"{_WRAP_OPEN}(?:(?:전공|학과|학부|계열|학년)\s*(?:은|는|에)?\s*"
    rf"(?:무관|불문|제한\s*없(?:음|이)?)|전\s*학년(?:\s*대상)?){_WRAP_CLOSE}"
)
_NO_RESTRICTION_FIELDS = frozenset({"department", "grade"})


def _spaced(word: str) -> str:
    """양식 칸 이름은 글자 사이를 벌려 쓰기도 한다: "성 별", "학 년"."""
    return r"\s*".join(word)


_FORM_LABELS = (
    "성명",
    "성별",
    "생년월일",
    "학교명",
    "학과",
    "전공",
    "학년",
    "학번",
    "성적",
    "평점",
    "소득분위",
    "소득구간",
    "주소",
    "연락처",
)
_FORM_LABEL_QUOTE = re.compile(
    rf"{_WRAP_OPEN}(?:{'|'.join(_spaced(label) for label in _FORM_LABELS)})"
    rf"(?:\s*[(（]?\s*{_PERIOD_CORE}\s*[)）]?)?{_WRAP_CLOSE}"
)

_EXCLUSION = re.compile(r"제외|불가|수\s*없|선발하지\s*않|지원하지\s*못|대상이?\s*아님")
_NEGATIVE = re.compile(r"제외|불가|없|않|아닌|아님|못")
# 제외 표지가 어느 절에 붙었는지 가르는 경계: 괄호, 쉼표, "단", "다만"
_CLAUSE_BREAK = re.compile(r"[(（\[,，;]|(?<![가-힣])단[,\s]|다만")
_STATUS_WORDS = {"ENROLLED": "재학", "ON_LEAVE": "휴학", "GRADUATED": "졸업"}
_GENDER_WORDS = {"MALE": "남", "FEMALE": "여"}

# 학적 낱말에 붙어 지원 대상을 더 좁히는 말. 재학생이라는 값만으로는 뜻이 달라진다.
_ENROLLMENT_QUALIFIER = re.compile(
    r"장애|특성화고|고등학생|고교생|고등학교|방송\s*[·ㆍ・]?\s*통신|사이버\s*대|대학원|유학생|외국인"
    r"|편입|신입|졸업\s*예정|수료|초과\s*학기"
)
_DEPARTMENT_ONLY = re.compile(r"만\s*(?:선발|지원|모집|신청|가능|근로)")

# "평가점수"의 "가점"은 우대가 아니다.
_PREFERENCE = re.compile(
    r"우대|우선\s*(?:선발|지원|선정|순위|배정)|우선적|가산점|(?<![가-힣])가점|배점"
)

# 인용문이 OR 연결어에서 끊겼다: "전문대 1학년 2학기 이상 또는", "3학년 이상이거나,"
# 이어지는 갈래가 인용문 밖에 있으므로 이 값만으로 판정하면 안 된다.
_TRAILING_OR = re.compile(r"(?:또는|혹은|거나)[\s.,;:·ㆍ/)\]】〕]*$")

# 내국인·외국인 두 값으로 가를 수 없게 하는 말. 받아 주는 단서("복수국적자 지원 가능")인지 좁히는
# 단서("영주권자 제외")인지는 가리지 않는다. 낮추면 확인 필요가 되고, 틀린 EQ는 틀린 부적격이 된다.
_NATIONALITY_AMBIGUOUS = re.compile(
    r"복수\s*국적|이중\s*국적|다중\s*국적|재외\s*국민|재[일외]\s*한국인|동포|교포"
    r"|영주권|영주\s*자격|시민권|귀화|보유\s*(?:했|하였)|가졌[던었]|국적\s*(?:불문|무관)"
)
_FOREIGN_STUDENT = "유학생"
_STARTS_WITH_FOREIGN_STUDENT = re.compile(r"\s*유학생")
# 국적 값 조건의 인용문 바로 뒤가 다른 집단으로 이어진다: "내국인 학생| 및 외국인 유학생".
# 두 집단이 모두 대상이므로 한쪽 값만 남기면 다른 쪽이 부적격이 된다.
_OTHER_GROUP_NEXT = re.compile(
    r"\s*(?:유학생|학생|자)?\s*(?:및|와|과|,|，|·|ㆍ|/|또는|혹은|이나|그리고|and\s|or\s)\s*"
    r"(?:외국인|외국\s*국적|내국인|한국인|대한민국\s*국적|유학생|international|foreign|korean)",
    re.IGNORECASE,
)

_RANGE_MARK = r"\s*[~∼～\-–]\s*"
_INCOME_RANGE = re.compile(rf"\d+\s*(?:구간|분위)?{_RANGE_MARK}\d+\s*(?:구간|분위)")


def refine(
    requirement: Requirement,
    *,
    exclusion_title: str | None = None,
    quote_tails: tuple[str, ...] = (),
) -> Refined:
    """조건 하나를 그대로 두거나, 고치거나, 뺀다. 그 조건의 인용문·설명·값만 본다.

    exclusion_title은 인용문이 "선발제외대상" 같은 제외 제목 아래의 항목일 때 그 제목이다
    (exclusion_title.py가 원문에서 찾는다). quote_tails는 인용문이 원문에서 놓인 곳마다 그 바로
    뒤의 글이다(quote_tail.py가 찾는다. 국적 조건에만 넘긴다). 이 함수는 원문을 읽지 않는다.
    """
    quote = requirement.source_quote or ""
    rules: list[Rule] = []

    # 1. 뺌
    if _is_gender_for_everyone(requirement, quote):
        return Refined(None, (Rule.GENDER_ALL,))
    fragment = _fragment_rule(requirement, quote)
    if fragment is not None:
        return Refined(None, (fragment,))
    if "봉사" not in quote and _WORK_HOURS.search(quote) and not _is_work_qualification(quote):
        return Refined(None, (Rule.WORK_HOURS,))
    if _is_procedure_only(quote):
        return Refined(None, (Rule.PROCEDURE,))
    if requirement.field == "volunteerHours" and "봉사" not in quote:
        if _WORK.search(quote) and not _is_work_qualification(quote):
            return Refined(None, (Rule.WORK_HOURS,))
        requirement = _as_text(requirement, field="other")
        rules.append(Rule.NOT_VOLUNTEER)

    # 2. 우대·가점
    in_description = _PREFERENCE.search(requirement.description) is not None
    in_quote = _PREFERENCE.search(quote) is not None
    if _is_optional_nationality(requirement) and in_quote:
        # 국적 우대는 값 조건 그대로 둔다(nationalityType + EQ + required false. 12/13 Backend와
        # 정한 형식). Backend는 우대 조건을 판정에 넣지 않으므로 값이 달라도 부적격이 되지 않는다.
        pass
    elif _is_optional_nationality(requirement) and not in_description:
        # 모델이 우대라고 냈는데 인용문에도 설명에도 우대 표지가 없다
        # ("외국인은 영어 서류 작성 가능"). 값 조건으로 두지 않는다.
        requirement = _as_text(requirement)
        rules.append(Rule.NATIONALITY_PREFERENCE_UNMARKED)
    elif in_description or (in_quote and requirement.operator == "TEXT"):
        if requirement.required or requirement.operator != "TEXT":
            requirement = _as_text(requirement, required=False)
            rules.append(Rule.PREFERENCE)
    elif in_quote:
        # 모델은 필수 값 조건으로 읽었는데 구절에 우대 표지가 있다. 필수는 두고 자동 판정만 막는다.
        requirement = _as_text(requirement)
        rules.append(Rule.PREFERENCE_MIXED)

    # 3. 값 조건 낮춤
    if requirement.operator != "TEXT":
        rule = _downgrade_rule(requirement, quote, quote_tails)
        if rule is not None:
            requirement = _as_text(requirement)
            rules.append(rule)

    # 4. 학년 범위: 양 끝 두 값만 적힌 IN을 사이 값으로 채운다.
    filled = _filled_grade_range(requirement, quote)
    if filled is not None:
        requirement = requirement.model_copy(update={"expected_value": filled})
        rules.append(Rule.GRADE_RANGE)

    # 5. 제외 문장의 설명이 긍정문이면 원문 구절로 바꾼다.
    if _EXCLUSION.search(quote) and not _NEGATIVE.search(requirement.description):
        requirement = requirement.model_copy(update={"description": quote})
        rules.append(Rule.EXCLUSION_DESCRIPTION)

    # 6. 제외라는 말이 제목에만 있는 항목: "□ 선발제외대상 1) 휴학생, 초과학기생"
    #    인용문에 제외 표지가 있으면 3번과 5번이 이미 봤으므로 건드리지 않는다.
    if exclusion_title and not _EXCLUSION.search(quote):
        changes: dict[str, object] = {}
        if requirement.operator != "TEXT":
            # "평점 3.0에 미달하는 학생"이 값 조건으로 나오면 자동 판정이 거꾸로 된다.
            changes.update(_text_changes(requirement))
        if not _NEGATIVE.search(requirement.description):
            # 문장을 지어내지 않고 원문의 제목과 항목을 그대로 잇는다. "지원할 수 없다"로 쓰면
            # 결격 사유(선발 뒤 자격을 잃는 사유) 같은 제목에서 뜻이 달라진다.
            changes["description"] = exclusion_description(exclusion_title, quote)
        if changes:
            requirement = requirement.model_copy(update=changes)
            rules.append(Rule.EXCLUSION_TITLE)

    return Refined(requirement, tuple(rules))


def exclusion_description(title: str, quote: str) -> str:
    """제외 제목 아래 항목의 설명. priority.py가 이 모양에서 제목을 다시 읽는다."""
    return f"{title}: {quote}"


def refine_group(
    requirements: list[Requirement], *, nationality_values: frozenset[str] = frozenset()
) -> GroupRefined:
    """공고 하나의 조건 전체를 보고, 함께 두면 판정이 틀어지는 필수 값 조건을 TEXT로 낮춘다.

    Backend는 필수 조건을 하나씩 판정해 AND로 묶는다. 같은 field의 필수 값 조건(TEXT가 아닌 조건)을
    함께 보고 아래에 해당하면 그 field의 필수 값 조건을 모두 낮춘다. required와 인용문은 그대로다.
    - 함께 만족하는 값이 없다(`grade IN [1, 2]`와 `grade GTE 3`, 값이 다른 `EQ` 둘): 모든 학생이
      부적격이 된다. 모든 field에서 본다.
    - 값이 서로 다르다(`grade GTE 3`과 `grade GTE 1`): 대상 집단에 따라 갈린 기준이다. 학년만 본다.

    값의 형식이 계약에 맞지 않는 조건(`age LTE "39"`, `grade EQ "3"`, 빈 `IN`)은 판단에 넣지 않고
    그대로 둔다. 계약 검사가 그 조건을 빼고 requirementsComplete를 낮춰야 하는데, 여기서 함께 낮추면
    정상 조건까지 TEXT가 되고 둘 다 계약을 통과해 버린다.

    낮추는 조건 가운데 같은 출처의 EQ 값이 VALUE_LIST_MIN종 이상이면(대상 국가 목록이
    `residenceAddress EQ` 141개로 뽑힌 경우) 목록으로 보고 TEXT 조건 하나로 합친다.
    인용문은 원문에 있어야 하므로 첫 항목의 것을 쓴다. _VALUE_LIST_FIELDS에서만 합친다.

    nationality_values는 조건 하나 후처리(refine) 전의 필수 국적 값이다. 거기에 KOREAN과 FOREIGNER가
    모두 있으면 남은 필수 국적 값 조건을 모두 낮춘다. refine이 한쪽만 먼저 낮추면("내국인 학생| 및
    외국인 유학생"의 KOREAN) 위 규칙은 남은 쪽 하나만 보게 되어 그 값이 그대로 남기 때문이다.
    """
    applied: list[Rule | None] = [None] * len(requirements)
    changed: dict[int, Requirement] = {}
    removed: set[int] = set()
    by_field: dict[str, list[int]] = {}
    for position, requirement in enumerate(requirements):
        if (
            requirement.required
            and requirement.operator != "TEXT"
            and has_valid_expected_value(
                requirement.field, requirement.operator, requirement.expected_value
            )
        ):
            by_field.setdefault(requirement.field, []).append(position)
    for field, members in by_field.items():
        rule = _group_rule(field, [requirements[position] for position in members])
        if rule is None:
            continue
        for position in members:
            changed[position] = _as_text(requirements[position])
            applied[position] = rule
        if field not in _VALUE_LIST_FIELDS:
            continue
        by_source: dict[str | None, list[int]] = {}
        for position in members:
            if requirements[position].operator != "EQ":
                continue
            location = requirements[position].source_location
            by_source.setdefault(location.document_id if location else None, []).append(position)
        for group in by_source.values():
            count = len({repr(requirements[position].expected_value) for position in group})
            if count < VALUE_LIST_MIN:
                continue
            first = requirements[group[0]]
            changed[group[0]] = _as_text(
                first,
                description=(
                    f"다음 목록 중 하나에 해당({count}개 항목, 원문의 목록 확인): "
                    f"{first.source_quote} 등"
                ),
            )
            removed.update(group[1:])
            for position in group:
                applied[position] = Rule.VALUE_LIST
    if NATIONALITY_VALUES <= nationality_values:
        for position, requirement in enumerate(requirements):
            if position not in changed and _is_required_nationality_value(requirement):
                changed[position] = _as_text(requirement)
                applied[position] = Rule.CONFLICTING_VALUES
    kept = [
        changed.get(position, requirement)
        for position, requirement in enumerate(requirements)
        if position not in removed
    ]
    return GroupRefined(kept, tuple(applied))


def _group_rule(field: str, group: list[Requirement]) -> Rule | None:
    """같은 field의 필수 값 조건들에 걸리는 공고 단위 규칙. 걸리지 않으면 None."""
    # 값이 모두 같으면 같은 조건이 여러 번 뽑힌 것이다. 중복 제거(extractor)에 맡긴다.
    if len({_value_key(item) for item in group}) < 2:
        return None
    if not _can_all_pass(group):
        return Rule.CONFLICTING_VALUES
    if field in _DIFFERENT_VALUE_FIELDS:
        return Rule.DIFFERENT_VALUES
    return None


def _can_all_pass(group: list[Requirement]) -> bool:
    """모든 조건을 함께 만족하는 값이 하나라도 있는지.

    조건에 적힌 값만 넣어 보면 된다. EQ·IN이 있으면 함께 만족하는 값은 그 목록 안에 있고,
    GTE·LTE만 있으면 겹치는 구간의 아래 끝이 GTE에 적힌 값이다.
    """
    candidates = [value for item in group for value in _values(item)]
    return any(all(_accepts(item, value) for item in group) for value in candidates)


def _accepts(requirement: Requirement, value: object) -> bool:
    if requirement.operator in ("GTE", "LTE"):
        bound = requirement.expected_value
        if not _is_number(value) or not _is_number(bound):
            return False
        return value >= bound if requirement.operator == "GTE" else value <= bound
    return any(_same_value(value, option) for option in _values(requirement))


def _same_value(left: object, right: object) -> bool:
    if _is_number(left) and _is_number(right):
        return left == right
    return type(left) is type(right) and left == right


def _is_number(value: object) -> bool:
    return type(value) in (int, float)


def _value_key(requirement: Requirement) -> tuple[object, ...]:
    """값이 같은 조건인지 비교하는 키. `EQ 3`과 `IN [3]`, `3`과 `3.0`은 같다."""
    if requirement.operator in ("GTE", "LTE"):
        return requirement.operator, _plain(requirement.expected_value)
    return "IN", frozenset(_plain(value) for value in _values(requirement))


def _plain(value: object) -> object:
    if _is_number(value):
        return float(value)
    return value if type(value) is str else repr(value)


def _text_changes(requirement: Requirement) -> dict[str, object]:
    """값 조건을 TEXT로 낮출 때 바꾸는 값. 국적은 TEXT로 보낼 수 없어 field를 other로 옮긴다."""
    changes: dict[str, object] = {"operator": "TEXT", "expected_value": None, "gpa_scale": None}
    if requirement.field == NATIONALITY_FIELD:
        changes["field"] = OTHER_FIELD
    return changes


def _as_text(requirement: Requirement, **changes: object) -> Requirement:
    return requirement.model_copy(update={**_text_changes(requirement), **changes})


def _is_required_nationality_value(requirement: Requirement) -> bool:
    return (
        requirement.field == NATIONALITY_FIELD
        and requirement.required
        and requirement.operator == "EQ"
        and requirement.expected_value in NATIONALITY_VALUES
    )


def _is_optional_nationality(requirement: Requirement) -> bool:
    return (
        requirement.field == NATIONALITY_FIELD
        and requirement.operator == "EQ"
        and not requirement.required
    )


def _values(requirement: Requirement) -> list[object]:
    value = requirement.expected_value
    return list(value) if type(value) is list else [value]


def _ends_with_person(quote: str) -> bool:
    return _PERSON_TAIL.search(_TRAILING.sub("", quote)) is not None


def _is_work_qualification(quote: str) -> bool:
    """근로·근무 시간을 말하지만 운영 규칙이 아니라 지원자의 자격이다.

    "주 18시간 이상 근로 가능한 자"처럼 사람을 가리키거나, 끝말과 상관없이 "주 18시간 이상
    근로 가능"처럼 그만큼 일할 수 있어야 한다는 말이면 자격이다. "1일 최대 8시간 근로 가능",
    "월 80시간 근로 가능"처럼 상한이나 기간별 시간을 정하는 말은 운영 규칙이다.
    """
    if _ends_with_person(quote):
        return True
    return _WORK_AVAILABLE.search(quote) is not None and _WORK_LIMIT.search(quote) is None


def _is_gender_for_everyone(requirement: Requirement, quote: str) -> bool:
    if requirement.field != "gender":
        return False
    if requirement.operator == "IN" and {"MALE", "FEMALE"} <= set(_values(requirement)):
        return True
    return _GENDER_ALL_QUOTE.search(quote) is not None


def _fragment_rule(requirement: Requirement, quote: str) -> Rule | None:
    """TEXT 조건의 인용문 전체가 아무도 걸러내지 않는 조각이면 그 규칙을 돌려준다.

    값 조건은 보지 않는다. 값이 있으면 Backend가 그 값으로 판정하므로 조각이라도 뜻이 있다.
    """
    if requirement.operator != "TEXT":
        return None
    if requirement.field in _NO_RESTRICTION_FIELDS and _NO_RESTRICTION_QUOTE.fullmatch(quote):
        return Rule.NO_RESTRICTION
    if _PERIOD_ONLY_QUOTE.fullmatch(quote):
        return Rule.PERIOD_ONLY
    if _FORM_LABEL_QUOTE.fullmatch(quote):
        return Rule.FORM_LABEL
    return None


def _is_procedure_only(quote: str) -> bool:
    """절차·서류·수칙 문장이고 자격을 말하는 표지가 없다."""
    stripped = _TRAILING.sub("", quote)
    looks_like_procedure = (
        _PROCEDURE_TAIL.search(stripped) is not None
        or _PROCEDURE_HEAD.search(stripped) is not None
        or _CONDUCT.search(stripped) is not None
    )
    if not looks_like_procedure:
        return False
    return _QUALIFICATION.search(_DOCUMENT.sub(" ", stripped)) is None


def _downgrade_rule(
    requirement: Requirement, quote: str, quote_tails: tuple[str, ...] = ()
) -> Rule | None:
    if _is_inverted_exclusion(requirement, quote):
        return Rule.EXCLUSION
    if requirement.field == NATIONALITY_FIELD:
        rule = _nationality_rule(requirement, quote, quote_tails)
        if rule is not None:
            return rule
    if requirement.field == "enrollmentStatus" and _ENROLLMENT_QUALIFIER.search(quote):
        return Rule.ENROLLMENT_QUALIFIER
    if requirement.field == "department" and _DEPARTMENT_ONLY.search(quote):
        return Rule.DEPARTMENT_ONLY
    if requirement.field == "incomeBracket" and _INCOME_RANGE.search(quote):
        return Rule.INCOME_RANGE
    if _PROCEDURE_ACTION.search(quote):
        return Rule.PROCEDURE_MIXED
    if _TRAILING_OR.search(quote):
        return Rule.TRAILING_OR
    return None


def _nationality_rule(
    requirement: Requirement, quote: str, quote_tails: tuple[str, ...]
) -> Rule | None:
    """국적 값 조건을 그대로 두면 안 되는 모양. 인용문, 설명, 원문의 인용문 바로 뒤 글을 본다."""
    texts = (quote, requirement.description, *quote_tails)
    if any(_NATIONALITY_AMBIGUOUS.search(text) for text in texts):
        return Rule.NATIONALITY_AMBIGUOUS
    if any(_EXCLUSION.search(first_clause(tail)) for tail in quote_tails):
        # "신청 대상: 외국인 유학생 제외"에서 "외국인"만 인용했다. 첫 마디만 본다. 붙은 단서
        # ("재학생 ※ 신·편입생 제외", "외국인 유학생(교환학생 제외)")는 다른 조건을 좁힐 뿐이다.
        return Rule.NATIONALITY_EXCLUDED_AFTER
    if any(_OTHER_GROUP_NEXT.match(tail) for tail in quote_tails):
        return Rule.NATIONALITY_OTHER_GROUP_AFTER
    if (
        requirement.required
        and requirement.expected_value == "FOREIGNER"
        and not _names_foreign_student(quote, quote_tails)
    ):
        # "외국인 대학생을 위한 ○○ 장학금"처럼 사업 이름에 붙은 "외국인"은 지원 자격이 아니다.
        # 해외 기관의 공고면 한국 학생이 대상이다. "외국인 유학생"일 때만 값 조건으로 둔다.
        return Rule.FOREIGNER_NOT_STUDENT
    return None


def _names_foreign_student(quote: str, quote_tails: tuple[str, ...]) -> bool:
    """인용문에 "유학생"이 있거나, 인용문이 놓인 모든 곳에서 바로 뒤가 "유학생"으로 이어진다."""
    if _FOREIGN_STUDENT in quote:
        return True
    return bool(quote_tails) and all(
        _STARTS_WITH_FOREIGN_STUDENT.match(tail) is not None for tail in quote_tails
    )


def _is_inverted_exclusion(requirement: Requirement, quote: str) -> bool:
    """제외 표지가 이 조건의 값 쪽에 붙어 있는지. "재학생(휴학생 제외)"의 ENROLLED는 해당 없다."""
    markers = list(_EXCLUSION.finditer(quote))
    if not markers:
        return False
    words = _value_words(requirement)
    if words is None:
        # 그 밖의 field는 Backend가 인용문을 다시 읽으므로 표지가 있으면 낮춘다.
        return True
    return any(
        word in _clause_before(quote, marker.start()) for marker in markers for word in words
    )


def _value_words(requirement: Requirement) -> list[str] | None:
    if requirement.field == "grade":
        return ["학년"]
    if requirement.field == "enrollmentStatus":
        table = _STATUS_WORDS
    elif requirement.field == "gender":
        table = _GENDER_WORDS
    else:
        return None
    words = [table.get(value) if type(value) is str else None for value in _values(requirement)]
    if any(word is None for word in words):
        return None
    return words


def _clause_before(quote: str, position: int) -> str:
    head = quote[:position]
    start = 0
    for match in _CLAUSE_BREAK.finditer(head):
        start = match.end()
    return head[start:]


def _filled_grade_range(requirement: Requirement, quote: str) -> list[int] | None:
    if requirement.field != "grade" or requirement.operator != "IN":
        return None
    values = _values(requirement)
    if len(values) != 2 or any(type(value) is not int for value in values):
        return None
    low, high = sorted(values)
    if high - low < 2:
        return None
    pattern = rf"(?<!\d){low}\s*(?:학년)?{_RANGE_MARK}{high}\s*학년"
    if re.search(pattern, quote) is None:
        return None
    return list(range(low, high + 1))
