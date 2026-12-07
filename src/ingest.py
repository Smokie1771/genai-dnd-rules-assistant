"""SRD 5.1 PDF -> data/chunks.jsonl

Splitting follows the document's own structure: headings are detected by font size
(25.9 chapter, 18 section, 13.9 / 12 subsections), then each section's text is cut
into ~220-word passages with a 40-word overlap. Each passage keeps its heading path
and start page so answers can cite it.

Run: python -m src.ingest
"""
import json
import re

import pymupdf

from . import config

HEADING_LEVELS = {25.9: 1, 18.0: 2, 13.9: 3, 12.0: 4}
HEADING_FONTS = ("GillSans", "Calibri-Bold")
CHUNK_WORDS = 220
OVERLAP = 40


def clean(text):
    text = text.replace("\xa0", " ").replace("\t", " ").replace("\r", " ")
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    # the PDF encodes a plain hyphen as "-" + soft hyphen + U+2010 + U+2011; ranges use U+2012/U+2013
    text = re.sub(r"[-\xad‐‑‒–]+", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def heading_level(span):
    size = round(span["size"], 1)
    if size in HEADING_LEVELS and span["font"].startswith(HEADING_FONTS):
        return HEADING_LEVELS[size]
    return None


def is_page_furniture(line_text, size):
    # running header "System Reference Document 5.1" and page numbers
    return (size in (10.8, 11.0) and ("System Reference Document" in line_text or line_text.isdigit())) \
        or (size == 10.8 and line_text.isdigit())


def read_sections(pdf_path):
    """Yields (heading_path, page, text) for each section of body text."""
    doc = pymupdf.open(pdf_path)
    path = [""] * 5
    buf, buf_page = [], 1

    def flush():
        text = clean(" ".join(buf))
        if text:
            yield " > ".join(h for h in path[1:] if h), buf_page, text

    for pno in range(len(doc)):
        page = doc[pno]
        for block in page.get_text("dict", sort=False)["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                line_text = clean("".join(s["text"] for s in spans))
                size = round(spans[0]["size"], 1)
                if is_page_furniture(line_text, size):
                    continue
                lvl = heading_level(spans[0])
                if lvl is not None and len(line_text) < 80:
                    # a heading can wrap on two lines: glue it to the previous heading line
                    if not buf and path[lvl] and lvl == getattr(read_sections, "_last_lvl", None):
                        path[lvl] = f"{path[lvl]} {line_text}"
                        continue
                    yield from flush()
                    buf = []
                    path[lvl] = line_text
                    for deeper in range(lvl + 1, 5):
                        path[deeper] = ""
                    buf_page = pno + 1
                    read_sections._last_lvl = lvl
                    continue
                read_sections._last_lvl = None
                if not buf:
                    buf_page = pno + 1
                buf.append(line_text)
    yield from flush()


def split_words(text, size=CHUNK_WORDS, overlap=OVERLAP):
    words = text.split()
    if len(words) <= size + overlap // 2:
        return [text]
    out, start = [], 0
    while start < len(words):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return out


def main():
    chunks = []
    for section, page, text in read_sections(config.RAW_PDF):
        if section.startswith("Legal Information") or len(text.split()) < 8 and not section:
            continue
        for piece in split_words(text):
            chunks.append({"id": len(chunks), "section": section or "SRD", "page": page, "text": piece})
    with open(config.CHUNKS, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    words = sum(len(c["text"].split()) for c in chunks)
    print(f"{len(chunks)} passages, {words} words, written to {config.CHUNKS}")


if __name__ == "__main__":
    main()
