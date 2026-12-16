"""
PDF loading and chunking service.

FIX B-11: The original code split each PDF *page* individually with a loop:
              for t in texts:           # t = one page
                  chunks.extend(splitter.split_text(t))
          This loses sentences that span page boundaries (e.g. a paragraph
          that starts on page 3 and ends on page 4 becomes two tiny,
          context-free fragments).  We now join all pages first, then chunk
          the full document once.
"""

from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader

from app.config.settings import get_settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)


def _format_page_range(labels: list[str]) -> str | None:
    if not labels:
        return None
    if len(labels) == 1 or labels[0] == labels[-1]:
        return labels[0]
    return f"{labels[0]}-{labels[-1]}"


def _map_chunks_to_pages(
    chunks: list[str],
    full_text: str,
    page_spans: list[tuple[int, int, str]],
) -> list[str | None]:
    """Map each chunk back to the PDF page label(s) it overlaps."""
    page_labels: list[str | None] = []
    search_cursor = 0

    for chunk in chunks:
        pos = full_text.find(chunk, search_cursor)
        if pos == -1:
            # Fallback if SentenceSplitter trimmed whitespace or normalized text
            snippet = chunk[:80].strip()
            pos = full_text.find(snippet, max(0, search_cursor - 200)) if snippet else -1

        if pos == -1:
            page_labels.append(None)
            continue

        chunk_start = pos
        chunk_end = pos + len(chunk)
        # Advance conservatively so overlapping chunks still find their start
        search_cursor = max(search_cursor, chunk_start + 1)

        matched = [
            label
            for span_start, span_end, label in page_spans
            if span_end > chunk_start and span_start < chunk_end
        ]
        page_labels.append(_format_page_range(matched))

    return page_labels


def load_and_chunk_pdf_with_pages(path: str) -> list[dict[str, str | None]]:
    """
    Load a PDF from *path* and return chunks paired with their source page label(s).

    Returns an empty list if the PDF contains no extractable text
    (e.g. a scanned/image-only PDF) instead of crashing.
    """
    settings = get_settings()
    splitter = SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"PDF file not found: {resolved}")

    logger.info("Loading PDF: %s", resolved)

    try:
        docs = PDFReader().load_data(file=resolved)
    except Exception as exc:
        logger.error("PDFReader failed for '%s': %s", resolved, exc)
        raise

    texts: list[str] = []
    page_spans: list[tuple[int, int, str]] = []
    cursor = 0

    for idx, doc in enumerate(docs):
        text = getattr(doc, "text", None)
        if not text or not text.strip():
            continue
        metadata = getattr(doc, "metadata", None) or {}
        label = str(metadata.get("page_label") or (idx + 1))
        if texts:
            cursor += 2  # "\n\n" separator
        start = cursor
        end = start + len(text)
        texts.append(text)
        page_spans.append((start, end, label))
        cursor = end

    if not texts:
        logger.warning("No extractable text found in '%s' (image-only PDF?)", resolved)
        return []

    # FIX B-11: join all pages FIRST, then split once across the full document.
    full_text = "\n\n".join(texts)
    chunks = splitter.split_text(full_text)
    page_labels = _map_chunks_to_pages(chunks, full_text, page_spans)

    logger.info(
        "Chunked '%s' → %d page(s), %d chunk(s) "
        "(chunk_size=%d, overlap=%d)",
        resolved.name,
        len(docs),
        len(chunks),
        settings.chunk_size,
        settings.chunk_overlap,
    )
    return [
        {"text": chunk, "page_label": label}
        for chunk, label in zip(chunks, page_labels)
    ]


def load_and_chunk_pdf(path: str) -> list[str]:
    """
    Load a PDF from *path* and return a list of text chunks.

    Returns an empty list if the PDF contains no extractable text
    (e.g. a scanned/image-only PDF) instead of crashing.
    """
    return [item["text"] for item in load_and_chunk_pdf_with_pages(path) if item["text"]]
