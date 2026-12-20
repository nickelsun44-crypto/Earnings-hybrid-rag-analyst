"""Exact PDF page snippet renderer with highlight boxes for Visual Proof."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pymupdf as fitz  # PyMuPDF

from app.config import RAW_PDF_DIR


def render_pdf_page_png(
    source_file: str,
    page_no: int,
    highlight_terms: Optional[List[str]] = None,
    dpi: int = 140,
    pdf_dir: Path = RAW_PDF_DIR,
) -> Optional[bytes]:
    """Render a 1-indexed PDF page to PNG bytes, optionally highlighting terms."""
    pdf_path = pdf_dir / source_file
    if not pdf_path.exists():
        return None
    doc = fitz.open(str(pdf_path))
    try:
        idx = max(0, min(len(doc) - 1, page_no - 1))
        page = doc[idx]
        if highlight_terms:
            for term in highlight_terms[:10]:
                t = term.strip()
                if len(t) < 3:
                    continue
                for rect in page.search_for(t):
                    annot = page.add_highlight_annot(rect)
                    annot.set_colors(stroke=(1.0, 0.88, 0.25))
                    annot.update()
        mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()
