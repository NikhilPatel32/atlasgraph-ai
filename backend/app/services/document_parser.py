from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import pymupdf

MAX_PDF_PAGES = 100
MAX_TEXT_CHARACTERS = 500_000

pdf_lock = Lock()


@dataclass
class ParsedPage:
    page_number: int | None
    text: str


class DocumentParseError(ValueError):
    pass


def parse_document(filename: str, content: bytes) -> list[ParsedPage]:

    extension = Path(filename).suffix.lower()

    if not content:
        raise DocumentParseError("The document is empty")

    if extension == ".pdf":
        pages = parse_pdf(content)

    elif extension in {".txt", ".md"}:
        pages = parse_text(content)

    else:
        raise DocumentParseError(f"Unsupported document format: {extension}")

    pages = [page for page in pages if page.text.strip()]

    if not pages:
        raise DocumentParseError("No extractable text found in the document")

    total_characters = sum(len(page.text) for page in pages)

    if total_characters > MAX_TEXT_CHARACTERS:
        raise DocumentParseError("Document contains too much text")

    return pages


def parse_pdf(content: bytes) -> list[ParsedPage]:

    pages = []

    try:
        with pdf_lock:
            with pymupdf.open(stream=content, filetype="pdf") as document:

                if document.needs_pass:
                    raise DocumentParseError(
                        "Password-protected PDFs are not supported"
                    )

                if len(document) > MAX_PDF_PAGES:
                    raise DocumentParseError("PDF exceeds the maximum page limit")

                for index, page in enumerate(document):

                    text = page.get_text("text", sort=True)

                    pages.append(ParsedPage(page_number=index + 1, text=text.strip()))

    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise DocumentParseError("Unable to read PDF document") from exc

    return pages


def parse_text(content: bytes) -> list[ParsedPage]:

    try:
        text = content.decode("utf-8-sig")

    except UnicodeDecodeError as exc:
        raise DocumentParseError("Text documents must use UTF-8 encoding") from exc

    return [ParsedPage(page_number=None, text=text.strip())]
