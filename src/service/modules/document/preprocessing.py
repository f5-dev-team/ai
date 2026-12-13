import re


class DocumentPreprocessor:
    SECTION_PATTERN = re.compile(
        r"(?=^(?:[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+\.|제\s*\d+\s*[장절]))",
        re.MULTILINE,
    )

    SENTENCE_PATTERN = re.compile(
        r"(?<=[!?])\s+"
        r"|(?<=[가-힣A-Za-z]\.)\s+"
        r"|\n(?=[□■▪●•※①②③④⑤⑥⑦⑧⑨⑩])"
    )

    # split_units가 긴 단위를 다시 자를 때 항목의 시작으로 보는 기호.
    # 본문은 줄바꿈 없이 한 줄로 오므로, 공백 뒤에 있으면 줄 중간이어도 자른다.
    # "-", "·", "*", "~"는 범위·나열에도 쓰여서 넣지 않는다(줄바꿈이 있으면 거기서 잘린다).
    UNIT_MARKER_PATTERN = re.compile(
        r"(?<=\s)(?:"
        r"[□■▪●•※○◯◦❍￭▶▷‣◈❐▢▣☞▸◾◉◆◇❖①-⑳]"
        r"|(?P<number>\d{1,2}\.)(?=\s+\D)"
        r"|\(\d{1,2}\)|\d{1,2}\)(?=\s)"
        r"|\([가나다라마바사아]\)|[가나다라마바사아][.)](?=\s)"
        r")"
    )

    @staticmethod
    def clean_text(text: str) -> str:
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        deduplicated_lines = []

        for line in lines:
            if not deduplicated_lines or line != deduplicated_lines[-1]:
                deduplicated_lines.append(line)

        return "\n".join(deduplicated_lines)

    @classmethod
    def split_sections(cls, text: str) -> list[str]:
        sections = [
            section.strip()
            for section in cls.SECTION_PATTERN.split(text)
            if section.strip()
        ]

        return sections

    @classmethod
    def split_sentences(cls, text: str) -> list[str]:
        sentences = [
            sentence.strip()
            for sentence in cls.SENTENCE_PATTERN.split(text)
            if sentence.strip()
        ]

        return sentences

    @classmethod
    def split_units(
            cls,
            text: str,
            max_chars: int = 120,
    ) -> list[str]:
        """분류 모델에 넣는 단위로 자른다. 학습 데이터와 추론이 같은 함수를 쓴다.

        split_sentences 결과를 그대로 쓰되, max_chars를 넘는 단위만 줄바꿈과
        목록 기호에서 다시 자르고 max_chars까지 이어 붙인다. 글자를 버리지 않는다
        (공백을 빼면 split_sentences 결과와 같다). 자를 곳이 없는 긴 단위는 그대로 둔다.
        """
        units: list[str] = []

        for sentence in cls.split_sentences(text):
            if len(sentence) <= max_chars:
                units.append(sentence)
            else:
                units.extend(cls._repack_unit(sentence, max_chars))

        return units

    @classmethod
    def _unit_cut_positions(cls, text: str) -> list[int]:
        cuts = {
            index + 1
            for index, char in enumerate(text)
            if char == "\n"
        }

        for match in cls.UNIT_MARKER_PATTERN.finditer(text):
            if match.group("number"):
                # "2026. 5. 6."의 "5.", "6."처럼 바로 앞이 "숫자."이면 목록 번호가 아니라 날짜다.
                # 앞 글 전체에 정규식 \d\.\s*$ 를 대 보는 것과 결과가 같다(isspace는 \s,
                # isdecimal은 \d와 같은 기준). 번호마다 앞 글을 복사해 훑지 않도록
                # 번호 바로 앞의 공백만 거슬러 올라간다.
                end = match.start()

                while end > 0 and text[end - 1].isspace():
                    end -= 1

                if end >= 2 and text[end - 1] == "." and text[end - 2].isdecimal():
                    continue

            cuts.add(match.start())

        return sorted(cut for cut in cuts if 0 < cut < len(text))

    @classmethod
    def _repack_unit(cls, text: str, max_chars: int) -> list[str]:
        cuts = cls._unit_cut_positions(text)
        bounds = [0, *cuts, len(text)]

        units: list[str] = []
        current = ""

        for start, end in zip(bounds, bounds[1:], strict=False):
            piece = text[start:end]

            if current.strip() and len((current + piece).strip()) > max_chars:
                units.append(current.strip())
                current = piece
            else:
                current += piece

        if current.strip():
            units.append(current.strip())

        return units

    @classmethod
    def chunk_text(
            cls,
            text: str,
            max_chars: int = 1200,
            overlap_sentences: int = 2,
    ) -> list[str]:
        sections = cls.split_sections(text)

        chunks: list[str] = []

        for section in sections:
            sentences = cls.split_sentences(section)

            current: list[str] = []
            current_length = 0

            for sentence in sentences:
                sentence_length = len(sentence) + 1

                if (
                        current
                        and current_length + sentence_length > max_chars
                ):
                    chunks.append("\n".join(current))

                    current = current[-overlap_sentences:]
                    current_length = sum(
                        len(item) + 1
                        for item in current
                    )

                current.append(sentence)
                current_length += sentence_length

            if current:
                chunks.append("\n".join(current))

        return chunks