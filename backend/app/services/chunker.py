from dataclasses import dataclass

from tokenizers import Tokenizer

from app.services.document_parser import ParsedPage


@dataclass
class TextChunk:
    index: int
    page_number: int | None
    text: str
    token_count: int


class Chunker:

    def __init__(self, model_name: str, chunk_size: int = 300, overlap: int = 50):

        if chunk_size <= 0 or not 0 <= overlap < chunk_size:
            raise ValueError("Invalid chunk size or overlap")

        self.chunk_size = chunk_size
        self.overlap = overlap

        self.tokenizer = Tokenizer.from_pretrained(model_name)

        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def split(self, pages: list[ParsedPage]) -> list[TextChunk]:

        chunks = []

        for page in pages:

            encoding = self.tokenizer.encode(page.text, add_special_tokens=False)

            offsets = encoding.offsets

            total_tokens = len(offsets)
            start = 0

            while start < total_tokens:

                end = min(start + self.chunk_size, total_tokens)

                start_char = offsets[start][0]
                end_char = offsets[end - 1][1]

                chunk_text = page.text[start_char:end_char].strip()

                if chunk_text:

                    chunks.append(
                        TextChunk(
                            index=len(chunks),
                            page_number=page.page_number,
                            text=chunk_text,
                            token_count=end - start,
                        )
                    )

                if end == total_tokens:
                    break

                start = end - self.overlap

        return chunks
