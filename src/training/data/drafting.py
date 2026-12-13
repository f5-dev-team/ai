"""dataset_v1 라벨 초안 규칙.

조건 추출 결과(field, 인용문)와 키워드로 분류 단위의 라벨 초안을 만든다.
초안은 사람이 검수하기 전의 값이다. 여기에는 규칙만 두고(순수 함수),
실제 공고를 읽어 파일을 만드는 일은 레포 밖 스크립트가 한다.

라벨의 뜻은 설계서 3.2를 따른다. OTHER는 "6개에 들지 않는 조건"이고,
조건이 아닌 문장은 라벨 없음([])이다.
"""

import random
import re
import string

from src.training.data.labels import LABEL_TO_ID, LABELS

# 조건 추출 응답의 field → 라벨. "other"는 키워드로 정한다(labels_for_condition).
FIELD_LABELS = {
    "grade": "ACADEMIC",
    "cumulativeGpa": "ACADEMIC",
    "previousSemesterGpa": "ACADEMIC",
    "department": "ACADEMIC",
    "enrollmentStatus": "ACADEMIC",
    "incomeBracket": "FINANCIAL",
    "residenceAddress": "PERSONAL_ELIGIBILITY",
    "age": "PERSONAL_ELIGIBILITY",
    "gender": "PERSONAL_ELIGIBILITY",
    "volunteerHours": "ACTIVITY",
}

# field가 "other"인 조건의 인용문·설명에서 찾는 낱말. 하나도 없으면 OTHER.
# "학년도"(연도 표기)와 "주민등록"의 "등록"은 학적이 아니라서 뺀다.
_CONDITION_KEYWORDS = {
    "ACADEMIC": re.compile(
        r"학점|평점|성적|백분위|학년(?!도)|재학|휴학|졸업|수료|입학|신입생|편입|복학"
        r"|학과|학부|전공|계열|단과대|이수|학적|재적"
    ),
    "FINANCIAL": re.compile(
        r"소득|분위|지원\s*구간|\d\s*구간|기초생활|수급|차상위|저소득|가계|경제적"
        r"|건강보험료|중위소득|장학금?\s*(?:수혜|수급|수령)|타\s*장학|교외\s*장학"
        r"|교내\s*장학|중복|이중\s*(?:수혜|지원)|학자금|등록금|생활비"
    ),
    "PERSONAL_ELIGIBILITY": re.compile(
        r"거주|주소|주민등록|출신|연령|나이|만\s*\d+\s*세|\d+\s*세\s*(?:이하|미만|이상|이내)"
        r"|성별|여학생|남학생|여성|남성|보훈|유공자|다문화|장애|북한이탈|탈북"
        r"|한부모|다자녀|자녀|부모|보호자|가정|가족|세대|조손|소년소녀"
        r"|자립준비|보호종료|보호연장|외국인|국적|유학생|재외|군\s*복무|병역"
    ),
    "ACTIVITY": re.compile(
        r"봉사|수상|입상|자격증|어학|토익|TOEIC|TOEFL|공모전|대회|인턴|동아리"
        r"|학생회|임원|대외\s*활동|교내\s*활동|비교과|멘토링|경력",
        re.IGNORECASE,
    ),
    "ADMINISTRATIVE": re.compile(
        r"제출|서류|추천|증명서|확인서|신청서|동의서|통지서|사본|면접|서명|날인"
        r"|계좌|통장|수여식|오리엔테이션|참석|사전\s*교육"
    ),
    "PERIOD": re.compile(
        r"(?:신청|접수|제출|모집|등록)\s*(?:기간|기한|마감)|마감|기한\s*내"
        r"|까지\s*(?:제출|신청|접수|등록)"
    ),
}

# 조건이 붙지 않은 단위에도 쓰는 좁은 규칙. 조건 추출 프롬프트가 서류·절차·기간을
# 뽑지 않아서 이 두 라벨은 추출 결과에서 거의 나오지 않는다.
_UNIT_KEYWORDS = {
    "ADMINISTRATIVE": re.compile(
        r"(?:제출|구비|증빙)\s*서류|서류\s*제출|추천서|증명서|신청서|동의서"
        r"|제출(?:하|해|할|함|바)|(?:제출|신청|접수)\s*방법"
    ),
    "PERIOD": re.compile(
        r"(?:신청|접수|제출|모집)\s*(?:기간|기한|일시|마감)|마감\s*(?:일|기한|시간)"
        r"|까지\s*(?:제출|신청|접수)|기한\s*내"
    ),
}

# 선발 명단처럼 개인을 가리키는 표시: 학번 모양 숫자(20으로 시작하는 9~10자리),
# 가운데를 가린 2~3글자 이름("김*수", "홍○○"), 가린 번호, 주민번호 모양.
# 낱말 뒤에 붙은 각주 표시("장학금*")나 목록 기호는 이름으로 보지 않는다.
_PERSONAL_IDENTIFIER = re.compile(
    r"(?<!\d)20[0-2]\d{6,7}(?!\d)"
    r"|(?<![가-힣])[가-힣][*＊○Ｏ]{1,2}[가-힣]?(?![가-힣])"
    r"|\d{2,}\*{2,}"
    r"|(?<!\d)\d{6}\s*-\s*[1-4*]"
)


# 문의처: 지역번호·휴대전화 앞자리(0으로 시작)가 있는 전화번호와 이메일 주소.
# 날짜("2026. 5. 6."), 연도 범위("2025-2026"), 점수는 걸리지 않는다.
_PHONE = re.compile(r"(?<!\d)(0\d{1,2})([\s.)-]{1,3})(\d{3,4})([\s.-]{1,3})(\d{4})(?!\d)")
_EMAIL = re.compile(r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+)((?:\.[A-Za-z0-9-]+)+)")


def _random_like(text: str, rng: random.Random) -> str:
    """글자 종류와 자릿수는 그대로 두고 숫자·영문자만 무작위로 바꾼다."""
    characters = []

    for character in text:
        if character in string.digits:
            characters.append(rng.choice(string.digits))
        elif character in string.ascii_lowercase:
            characters.append(rng.choice(string.ascii_lowercase))
        elif character in string.ascii_uppercase:
            characters.append(rng.choice(string.ascii_uppercase))
        else:
            characters.append(character)

    return "".join(characters)


def _different(text: str, rng: random.Random) -> str:
    """원래 값과 다른 값이 나올 때까지 뽑는다(우연히 같은 번호가 나오지 않게)."""
    for _ in range(20):
        candidate = _random_like(text, rng)

        if candidate != text:
            return candidate

    return candidate


def fake_contacts(text: str, rng: random.Random) -> tuple[str, int]:
    """전화번호와 이메일을 형식이 같은 가짜 값으로 바꾼다. (바꾼 글, 바꾼 개수)를 돌려준다.

    전화번호는 앞자리(지역번호, 010)와 구분 기호를 그대로 두고 뒤 두 묶음의 숫자를 바꾼다.
    이메일은 @ 앞과 도메인 첫 마디를 바꾸고 뒤(.ac.kr, .com)는 그대로 둔다.
    고정값(0000 등)을 쓰지 않는다. rng의 seed가 같으면 결과가 같다.
    """
    replaced = 0

    def phone(match: re.Match) -> str:
        nonlocal replaced
        replaced += 1
        area, first_gap, middle, second_gap, last = match.groups()
        numbers = _different(middle + last, rng)
        return area + first_gap + numbers[: len(middle)] + second_gap + numbers[len(middle):]

    def email(match: re.Match) -> str:
        nonlocal replaced
        replaced += 1
        local, domain, suffix = match.groups()
        return _different(local, rng) + "@" + _different(domain, rng) + suffix

    text = _PHONE.sub(phone, text)
    text = _EMAIL.sub(email, text)

    return text, replaced


def sort_labels(labels) -> list[str]:
    """중복을 없애고 LABELS 순서로 정렬한다. LABELS 밖의 이름이면 KeyError."""
    return sorted(set(labels), key=lambda label: LABEL_TO_ID[label])


def labels_for_condition(field: str, text: str) -> list[str]:
    """조건 하나의 라벨 초안. text는 인용문(과 설명)이다."""
    if field in FIELD_LABELS:
        return [FIELD_LABELS[field]]

    if field != "other":
        raise ValueError(f"모르는 field: {field}")

    matched = [
        label
        for label, pattern in _CONDITION_KEYWORDS.items()
        if pattern.search(text)
    ]

    return sort_labels(matched) if matched else ["OTHER"]


def keyword_labels(text: str) -> list[str]:
    """단위 글자만 보고 붙이는 초안. ADMINISTRATIVE와 PERIOD만 낸다."""
    return sort_labels(
        label
        for label, pattern in _UNIT_KEYWORDS.items()
        if pattern.search(text)
    )


def has_personal_identifier(text: str) -> bool:
    """학번·가린 이름처럼 개인을 가리키는 표시가 보이는지."""
    return _PERSONAL_IDENTIFIER.search(text) is not None


def compare_review(
        draft: list[list[str]],
        reviewed: list[list[str]],
) -> dict[str, dict[str, float | int | None]]:
    """같은 순서로 놓인 초안 라벨과 검수 라벨을 라벨별로 비교한다.

    kept: 초안에도 검수에도 있음, removed: 검수에서 지움, added: 검수에서 더함.
    draft_precision = kept / 초안 양성, draft_recall = kept / 검수 양성.
    분모가 0이면 None(임의 숫자를 만들지 않는다).
    """
    if len(draft) != len(reviewed):
        raise ValueError(f"행 수가 다르다: 초안 {len(draft)}, 검수 {len(reviewed)}")

    result = {}

    for label in LABELS:
        kept = removed = added = 0

        for draft_labels, reviewed_labels in zip(draft, reviewed, strict=True):
            in_draft = label in draft_labels
            in_reviewed = label in reviewed_labels

            if in_draft and in_reviewed:
                kept += 1
            elif in_draft:
                removed += 1
            elif in_reviewed:
                added += 1

        result[label] = {
            "draft": kept + removed,
            "reviewed": kept + added,
            "kept": kept,
            "removed": removed,
            "added": added,
            "draft_precision": kept / (kept + removed) if kept + removed else None,
            "draft_recall": kept / (kept + added) if kept + added else None,
        }

    return result
