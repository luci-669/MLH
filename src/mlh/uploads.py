"""In-memory validation and extraction for uploaded PDFs and photos."""

from __future__ import annotations

import base64
from dataclasses import dataclass

import pymupdf

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_PDF_PAGES = 10
MAX_DOC_TEXT_CHARS = 30_000
SCANNED_PAGE_MIN_CHARS = 40
RENDER_DPI = 120


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails size, type, or page-count checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class PreparedUpload:
    doc_type: str  # "typed_pdf" | "scanned_pdf" | "mixed_pdf" | "image"
    page_count: int
    text: str
    images: list[dict[str, str]]  # [{"type": "image", "mime_type": ..., "data": b64}]


def detect_mime_type(data: bytes) -> str | None:
    """Detect supported file type strictly by magic bytes."""
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _encode_image_block(image_bytes: bytes, mime_type: str) -> dict[str, str]:
    return {
        "type": "image",
        "mime_type": mime_type,
        "data": base64.b64encode(image_bytes).decode("ascii"),
    }


def prepare_upload(data: bytes) -> PreparedUpload:
    """Validate and extract text/images strictly in memory (never writes to disk)."""
    if not data:
        raise UploadValidationError("Uploaded file is empty.", status_code=400)
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadValidationError("File exceeds the 5 MB limit.", status_code=413)

    mime = detect_mime_type(data)
    if mime is None:
        raise UploadValidationError(
            "Unsupported file type. Upload a PDF, JPEG, PNG, or WebP image.",
            status_code=400,
        )

    if mime != "application/pdf":
        return PreparedUpload(
            doc_type="image",
            page_count=1,
            text="",
            images=[_encode_image_block(data, mime)],
        )

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise UploadValidationError("Could not read PDF file.", status_code=400) from exc

    with doc:
        if doc.is_encrypted:
            raise UploadValidationError("Password-protected PDFs are not supported.", status_code=400)
        if doc.page_count < 1:
            raise UploadValidationError("PDF has no pages.", status_code=400)
        if doc.page_count > MAX_PDF_PAGES:
            raise UploadValidationError(
                f"PDF has {doc.page_count} pages. Maximum allowed is {MAX_PDF_PAGES} pages.",
                status_code=400,
            )

        page_texts: list[str] = []
        images: list[dict[str, str]] = []
        scanned_pages = 0
        typed_pages = 0

        for idx, page in enumerate(doc):
            txt = page.get_text("text").strip()
            if len(txt) >= SCANNED_PAGE_MIN_CHARS:
                typed_pages += 1
                page_texts.append(f"[Page {idx + 1}]\n{txt}")
            else:
                scanned_pages += 1
                if txt:
                    page_texts.append(f"[Page {idx + 1} (sparse text)]\n{txt}")
                pix = page.get_pixmap(dpi=RENDER_DPI)
                images.append(_encode_image_block(pix.tobytes("jpeg"), "image/jpeg"))

        combined_text = "\n\n".join(page_texts)[:MAX_DOC_TEXT_CHARS]
        if scanned_pages and typed_pages:
            doc_type = "mixed_pdf"
        elif scanned_pages:
            doc_type = "scanned_pdf"
        else:
            doc_type = "typed_pdf"

        return PreparedUpload(
            doc_type=doc_type,
            page_count=doc.page_count,
            text=combined_text,
            images=images,
        )
