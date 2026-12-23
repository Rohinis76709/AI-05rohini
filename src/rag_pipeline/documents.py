# documents.py: loads supported file formats and extracts clean text with section metadata

from dataclasses import dataclass
from pathlib import PurePath
import re

from bs4 import BeautifulSoup
from pypdf import PdfReader

from rag_pipeline.errors import InvalidDocumentError


# Keep extracted text associated with the source heading and optional PDF page.
@dataclass(frozen=True)
class DocumentSection:
    heading: str | None
    text: str
    page_number: int | None = None


# Normalize Markdown headings and preserve section boundaries for chunking.
def _markdown_sections(text: str) -> list[DocumentSection]:
    sections: list[DocumentSection] = []
    heading: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if match:
            if "\n".join(lines).strip():
                sections.append(DocumentSection(heading, "\n".join(lines).strip()))
            heading = match.group(1).strip()
            lines = []
        else:
            lines.append(line)
    if "\n".join(lines).strip():
        sections.append(DocumentSection(heading, "\n".join(lines).strip()))
    return sections or [DocumentSection(None, text.strip())]


# Extract text from HTML while retaining headings as section labels.
def _html_sections(text: str) -> list[DocumentSection]:
    soup = BeautifulSoup(text, "html.parser")
    for node in soup(["script", "style", "noscript", "svg"]):
        node.decompose()
    sections: list[DocumentSection] = []
    heading: str | None = None
    blocks: list[str] = []
    for element in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li"]):
        value = " ".join(element.get_text(" ", strip=True).split())
        if not value:
            continue
        if element.name and element.name.startswith("h"):
            if blocks:
                sections.append(DocumentSection(heading, "\n".join(blocks)))
            heading = value
            blocks = []
        else:
            blocks.append(value)
    if blocks:
        sections.append(DocumentSection(heading, "\n".join(blocks)))
    if not sections:
        plain = " ".join(soup.get_text(" ", strip=True).split())
        sections.append(DocumentSection(None, plain))
    return sections


# Read PDF pages independently so retrieved chunks can cite their page numbers.
def _pdf_sections(content: bytes) -> list[DocumentSection]:
    import io

    try:
        reader = PdfReader(io.BytesIO(content), strict=True)
        sections = [
            DocumentSection(None, page.extract_text() or "", page_number=index + 1)
            for index, page in enumerate(reader.pages)
        ]
    # Malformed PDFs can fail while pages are read, with errors beyond pypdf's own types.
    except Exception as error:
        raise InvalidDocumentError("The uploaded PDF is malformed or encrypted.") from error
    return [section for section in sections if section.text.strip()]


# Reduce a client-supplied filename to a printable basename used as the citation source.
def safe_filename(filename: str) -> str:
    basename = PurePath(filename.replace("\\", "/")).name
    name = "".join(character for character in basename if character.isprintable()).strip()
    if not name:
        raise InvalidDocumentError("An upload filename is required.")
    if len(name) > 255:
        raise InvalidDocumentError("The upload filename must be at most 255 characters.")
    return name


# Convert a supported upload into normalized sections without executing document content.
def load_document(filename: str, content: bytes) -> list[DocumentSection]:
    suffix = PurePath(filename).suffix.lower()
    if suffix not in {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}:
        raise InvalidDocumentError(f"Unsupported file type {suffix or '(no extension)'}; use Markdown, text, HTML, or PDF.")
    if suffix == ".pdf":
        return _pdf_sections(content)
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise InvalidDocumentError(f"{filename} is not valid UTF-8 text.") from error
    if suffix in {".md", ".markdown"}:
        sections = _markdown_sections(text)
    elif suffix in {".html", ".htm"}:
        sections = _html_sections(text)
    else:
        sections = [DocumentSection(None, text.strip())]
    return [
        DocumentSection(section.heading, section.text, section.page_number)
        for section in sections
        if section.text.strip()
    ]
