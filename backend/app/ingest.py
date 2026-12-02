"""Document ingestion: parse -> split into sections -> chunk -> embed -> store."""
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import PurePath

from psycopg_pool import AsyncConnectionPool

from .config import settings
from .db import to_vector_literal
from .ml_client import MLClient
from .textutil import normalize_for_search

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt"}

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


@dataclass
class Section:
    heading: str | None
    page: int | None
    text: str


@dataclass
class Chunk:
    index: int
    heading: str | None
    page: int | None
    content: str        # shown to the user and sent to the LLM
    indexed_text: str   # title + heading + content: what we embed and keyword-index


# ---------------------------------------------------------------- parsing

def _parse_markdown(text: str) -> tuple[str | None, list[Section]]:
    title, heading, buf, sections = None, None, [], []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(heading, None, body))

    for line in text.splitlines():
        m = _MD_HEADING.match(line)
        if m:
            flush()
            buf = []
            heading = m.group(2).strip()
            if title is None and len(m.group(1)) == 1:
                title = heading
        else:
            buf.append(line)
    flush()
    return title, sections


def _parse_pdf(data: bytes) -> tuple[str | None, list[Section]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    sections = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(None, i + 1, text))
    title = (reader.metadata.title if reader.metadata else None) or None
    return title, sections


def _parse_docx(data: bytes) -> tuple[str | None, list[Section]]:
    import docx

    document = docx.Document(io.BytesIO(data))
    title, heading, buf, sections = None, None, [], []

    def flush():
        body = "\n\n".join(p for p in buf if p.strip()).strip()
        if body:
            sections.append(Section(heading, None, body))

    for p in document.paragraphs:
        style = (p.style.name or "").lower() if p.style is not None else ""
        if style.startswith("heading") or style == "title":
            flush()
            buf = []
            heading = p.text.strip() or heading
            title = title or heading
        else:
            buf.append(p.text)
    flush()
    for table in document.tables:
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        if rows:
            sections.append(Section("Table", None, "\n".join(rows)))
    return title, sections


def parse_file(filename: str, data: bytes) -> tuple[str, list[Section]]:
    ext = PurePath(filename).suffix.lower()
    if ext == ".pdf":
        title, sections = _parse_pdf(data)
    elif ext == ".docx":
        title, sections = _parse_docx(data)
    elif ext in {".md", ".markdown"}:
        title, sections = _parse_markdown(data.decode("utf-8", errors="replace"))
    elif ext == ".txt":
        title, sections = None, [Section(None, None, data.decode("utf-8", errors="replace"))]
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Use: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    return title or PurePath(filename).stem, sections


# ---------------------------------------------------------------- chunking

def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split an over-long paragraph by lines (tables, lists), then sentences, then hard cut."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    units = paragraph.split("\n") if "\n" in paragraph else _SENTENCE_END.split(paragraph)
    joiner = "\n" if "\n" in paragraph else " "
    pieces, cur = [], ""
    for u in units:
        if len(u) > max_chars:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.extend(_split_long(u, max_chars) if joiner == "\n" else
                          [u[i : i + max_chars] for i in range(0, len(u), max_chars)])
            continue
        if cur and len(cur) + len(u) + 1 > max_chars:
            pieces.append(cur)
            cur = u
        else:
            cur = f"{cur}{joiner}{u}" if cur else u
    if cur:
        pieces.append(cur)
    return pieces


def _tail(text: str, n: int) -> str:
    """Last ~n characters, starting at a word boundary (used for chunk overlap)."""
    if len(text) <= n:
        return text
    cut = text[-n:]
    space = cut.find(" ")
    return cut[space + 1 :] if 0 <= space < len(cut) // 2 else cut


def chunk_sections(title: str, sections: list[Section],
                   max_chars: int | None = None, overlap: int | None = None) -> list[Chunk]:
    max_chars = max_chars or settings.chunk_chars
    overlap = settings.chunk_overlap_chars if overlap is None else overlap
    chunks: list[Chunk] = []

    for sec in sections:
        heading = sec.heading if sec.heading != title else None
        prefix = " › ".join(x for x in (title, heading) if x)

        def emit(body: str):
            chunks.append(Chunk(
                index=len(chunks), heading=sec.heading, page=sec.page, content=body.strip(),
                indexed_text=f"{prefix}\n{body.strip()}" if prefix else body.strip(),
            ))

        paragraphs = [p.strip() for p in _PARAGRAPH_BREAK.split(sec.text) if p.strip()]
        units = [u for p in paragraphs for u in _split_long(p, max_chars)]
        cur = ""
        for u in units:
            if cur and len(cur) + len(u) + 2 > max_chars:
                emit(cur)
                cur = f"{_tail(cur, overlap)}\n\n{u}" if overlap else u
            else:
                cur = f"{cur}\n\n{u}" if cur else u
        if cur.strip():
            emit(cur)
    return chunks


# ---------------------------------------------------------------- store

async def ingest_document(pool: AsyncConnectionPool, ml: MLClient, filename: str, data: bytes) -> dict:
    ext = PurePath(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Use: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    digest = hashlib.sha256(data).hexdigest()
    async with pool.connection() as conn:
        cur = await conn.execute("SELECT id, num_chunks FROM documents WHERE content_hash = %s", (digest,))
        existing = await cur.fetchone()
    if existing:
        return {"id": str(existing["id"]), "filename": filename,
                "num_chunks": existing["num_chunks"], "status": "duplicate"}

    title, sections = parse_file(filename, data)
    chunks = chunk_sections(title, sections)
    if not chunks:
        raise ValueError("No text could be extracted (scanned PDFs need OCR, which is not included).")

    vectors = await ml.embed([c.indexed_text for c in chunks])

    async with pool.connection() as conn:
        async with conn.transaction():
            # Same filename, new content = an updated version: replace the old one (its chunks are
            # deleted by ON DELETE CASCADE) so outdated text can't be retrieved any more.
            cur = await conn.execute("DELETE FROM documents WHERE filename = %s RETURNING id", (filename,))
            replaced = await cur.fetchall()
            cur = await conn.execute(
                "INSERT INTO documents (filename, title, content_hash, num_chunks) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (filename, title, digest, len(chunks)),
            )
            doc_id = (await cur.fetchone())["id"]
            async with conn.cursor() as c:
                await c.executemany(
                    "INSERT INTO chunks (document_id, chunk_index, page, section, content, search_text, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s::vector)",
                    [
                        (doc_id, ch.index, ch.page, ch.heading, ch.content,
                         normalize_for_search(ch.indexed_text), to_vector_literal(vec))
                        for ch, vec in zip(chunks, vectors)
                    ],
                )
    return {"id": str(doc_id), "filename": filename, "title": title,
            "num_chunks": len(chunks), "status": "updated" if replaced else "indexed"}
