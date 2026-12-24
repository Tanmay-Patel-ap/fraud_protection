import base64
import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

SUPPORTED_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".doc", ".docx"}
TEXT_COLUMN_CANDIDATES = ("text", "message", "email text", "body", "v2", "content")
TABULAR_MARKERS = {"amount", "time_sec", "cat_1", "cat_2"}
MAX_FILE_BYTES = 10 * 1024 * 1024


def decode_text_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def extract_docx_text(raw: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            xml_bytes = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError("Could not read .docx file contents.") from exc
    root = ElementTree.fromstring(xml_bytes)
    paragraphs = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            text = "".join(node.text for node in elem.iter() if node.tag.endswith("}t") and node.text)
            if text.strip():
                paragraphs.append(text.strip())
    return "\n".join(paragraphs)


def extract_doc_text(raw: bytes) -> str:
    if raw[:2] == b"PK":
        return extract_docx_text(raw)
    if raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError("Legacy binary .doc files are not supported. Save as .docx or .txt.")
    return decode_text_bytes(raw)


def coerce_cell(value: str) -> Any:
    stripped = value.strip()
    if stripped == "":
        return None
    try:
        return float(stripped)
    except ValueError:
        return stripped


def parse_csv_items(raw_text: str) -> list[str | dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(raw_text))
    if not reader.fieldnames:
        raise ValueError("CSV file has no header row.")
    lower_map = {col.strip().lower(): col for col in reader.fieldnames}
    rows = list(reader)
    if not rows:
        raise ValueError("CSV file has no data rows.")
    if not TABULAR_MARKERS.issubset(lower_map):
        text_col = next((lower_map[name] for name in TEXT_COLUMN_CANDIDATES if name in lower_map), None)
        if text_col is not None:
            return [str(row[text_col]).strip() for row in rows if str(row.get(text_col, "")).strip()]
    return [{col: coerce_cell(val) for col, val in row.items()} for row in rows]


def parse_uploaded_file(filename: str, content_base64: str) -> list[str | dict[str, Any]]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {allowed}.")
    try:
        raw_bytes = base64.b64decode(content_base64, validate=True)
    except ValueError as exc:
        raise ValueError("Invalid base64 file content.") from exc
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise ValueError("File exceeds 10 MB limit.")

    if ext in {".txt", ".md"}:
        return [decode_text_bytes(raw_bytes)]
    if ext == ".docx":
        return [extract_docx_text(raw_bytes)]
    if ext == ".doc":
        return [extract_doc_text(raw_bytes)]

    text = decode_text_bytes(raw_bytes)
    if ext == ".json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON file: {exc}") from exc
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return parsed
        return [str(parsed)]
    return parse_csv_items(text)
