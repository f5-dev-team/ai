"""인용문(sourceQuote)이 출처 원문에 실제로 있는지 확인하고 위치를 정한다.

Backend는 본문 인용만 원문과 대조할 수 있고 첨부 전문은 갖고 있지 않다(계약 문서 6-5).
그래서 LLM이 돌려준 인용문이 그 출처에 글자 그대로 있는지 여기서 확인한다.
비교는 양쪽에 normalize_whitespace(Backend와 같은 공백 규칙)를 적용한 뒤에 한다.

이 모듈은 순수 함수만 둔다. 로그를 남기지 않고 입력을 고치지 않는다.
"""

import re
from dataclasses import dataclass
from decimal import Decimal

from src.service.modules.document_analysis.sources import SourceDocument, normalize_whitespace

# "3.5"가 추출 과정에서 "3. 5"로 갈라진 모양: 한 자리 숫자, 점, 공백, 숫자, 그리고 그 숫자가
# 학점 값으로 끝나는 표시(점, 이상, 이하, 이내, 미만, 초과, 만점, 닫는 괄호, 쉼표, 문장 끝).
# - 앞이 숫자나 점이면 제외한다: "2026. 3"(날짜), "1.3. 5"
# - 끝 표시가 없으면 제외한다: "1. 3학년 이상"(번호 목록), "(2026. 3. 1 기준)"(날짜),
#   "1. 3.5 이상"(번호 목록 뒤의 정상 소수)
_BROKEN_DECIMAL = re.compile(
    r"(?<![\d.])\d\.\s+\d+(?=\s*(?:점|이상|이하|이내|미만|초과|만점|[),]|$))"
)

# 인용문에 적힌 숫자 하나: "3", "4.5", "4.50". ASCII 숫자만 본다.
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")


@dataclass(frozen=True)
class QuoteMatch:
    # 공백을 정리한 인용문. 응답의 sourceQuote로 내보낸다.
    quote: str
    # 본문이면 None, 첨부면 요청에서 받은 documentId
    document_id: str | None
    # PDF에서 인용문이 한 페이지 안에 있을 때만 그 페이지 번호(1부터). 아니면 None
    page: int | None


class SourceIndex:
    """출처 하나의 대조용 텍스트. 조건마다 다시 정규화하지 않도록 한 번만 만든다."""

    def __init__(self, source: SourceDocument) -> None:
        self._document_id = source.document_id
        self._pages = tuple((page.page, normalize_whitespace(page.text)) for page in source.pages)
        # 페이지 경계에 걸친 문장을 찾기 위해 페이지를 공백 하나로 이어 붙인다.
        self._whole = normalize_whitespace(" ".join(page.text for page in source.pages))

    def locate(self, quote: str) -> QuoteMatch | None:
        """인용문이 이 출처에 있으면 위치를, 없거나 빈 문자열이면 None을 돌려준다."""
        normalized = normalize_whitespace(quote)
        if not normalized:
            return None
        for page_number, text in self._pages:
            if normalized in text:
                page = page_number if self._document_id is not None else None
                return QuoteMatch(normalized, self._document_id, page)
        if normalized in self._whole:
            return QuoteMatch(normalized, self._document_id, None)
        return None

    def enclosing_match(self, quote: str, pattern: re.Pattern[str]) -> str | None:
        """pattern이 일치한 원문 구간 중 인용문을 포함하면서 인용문보다 긴 것. 없으면 None.

        돌려주는 문자열은 공백을 정리한 원문의 일부라서 locate()로 다시 찾을 수 있다.
        """
        normalized = normalize_whitespace(quote)
        if not normalized:
            return None
        for text in (*(text for _, text in self._pages), self._whole):
            for match in pattern.finditer(text):
                span = match.group(0).strip()
                if normalized in span and span != normalized:
                    return span
        return None


def has_broken_decimal(quote: str) -> bool:
    """인용문에 "3. 5"처럼 갈라진 소수가 보이는지. 번호 목록("1. 3.5 이상")은 아니다."""
    return _BROKEN_DECIMAL.search(quote) is not None


def quote_has_number(quote: str, value: float) -> bool:
    """인용문에 적힌 숫자 중에 value와 같은 수가 있는지. 숫자로 비교한다(4.50 = 4.5).

    "14.5"나 "4.55" 안의 "4.5"는 다른 수라서 같다고 보지 않는다.
    """
    target = Decimal(str(value))
    return any(Decimal(number) == target for number in _NUMBER.findall(quote))
