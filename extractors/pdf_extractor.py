"""
PDF Data Extraction Module

Extracts figures, text, and metadata from PDF scientific papers using PyMuPDF.
Implements automated figure segmentation for multi-panel figures.
Reference: F1 score of 86% for segmentation (rule-based approach).
"""

import fitz  # PyMuPDF
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
from loguru import logger
from PIL import Image
import io


@dataclass
class ExtractedFigure:
    """Represents a figure extracted from a PDF."""
    figure_id: str
    page_number: int
    bbox: tuple  # (x0, y0, x1, y1)
    image_path: str
    caption: str = ""
    width: int = 0
    height: int = 0
    panels: list = field(default_factory=list)
    classification: str = ""
    confidence: float = 0.0


@dataclass
class ExtractedText:
    """Represents a text block extracted from a PDF."""
    text_id: str
    page_number: int
    content: str
    block_type: str = "paragraph"  # paragraph, heading, caption, table_text
    bbox: tuple = (0, 0, 0, 0)
    classification: str = ""


@dataclass
class PDFMetadata:
    """Metadata for a processed PDF document."""
    filename: str
    title: str = ""
    authors: list = field(default_factory=list)
    doi: str = ""
    num_pages: int = 0
    num_figures: int = 0
    num_tables: int = 0
    file_hash: str = ""


class PDFExtractor:
    """
    Extracts figures, text blocks, and metadata from PDF documents.
    
    Uses PyMuPDF (fitz) for PDF parsing, with rule-based figure
    segmentation for multi-panel figures.
    """

    def __init__(self, output_dir: Path, dpi: int = 300, min_figure_size: int = 100):
        self.output_dir = Path(output_dir)
        self.dpi = dpi
        self.min_figure_size = min_figure_size
        self.figures_dir = self.output_dir / "figures"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"PDFExtractor initialized | output_dir={output_dir} | dpi={dpi}")

    def extract(self, pdf_path: str) -> dict:
        """
        Main extraction method. Processes a PDF and returns all extracted data.
        
        Args:
            pdf_path: Path to the PDF file.
            
        Returns:
            Dictionary containing metadata, figures, and text blocks.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Processing PDF: {pdf_path.name}")

        doc = fitz.open(str(pdf_path))
        file_hash = self._compute_hash(pdf_path)

        metadata = self._extract_metadata(doc, pdf_path.name, file_hash)
        figures = self._extract_figures(doc, pdf_path.stem)
        text_blocks = self._extract_text(doc, pdf_path.stem)

        metadata.num_figures = len(figures)

        doc.close()

        result = {
            "metadata": asdict(metadata),
            "figures": [asdict(f) for f in figures],
            "text_blocks": [asdict(t) for t in text_blocks],
        }

        # Save extraction results
        output_json = self.output_dir / f"{pdf_path.stem}_extraction.json"
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        logger.info(
            f"Extraction complete | figures={len(figures)} | "
            f"text_blocks={len(text_blocks)} | saved={output_json.name}"
        )
        return result

    def _compute_hash(self, filepath: Path) -> str:
        """Compute SHA-256 hash of the PDF file."""
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def _extract_metadata(self, doc: fitz.Document, filename: str, file_hash: str) -> PDFMetadata:
        """Extract PDF metadata (title, authors, DOI, etc.)."""
        meta = doc.metadata or {}
        title = meta.get("title", "")
        author = meta.get("author", "")
        authors = [a.strip() for a in author.split(",")] if author else []

        # Attempt to find DOI in first page text
        doi = ""
        if doc.page_count > 0:
            first_page_text = doc[0].get_text("text")
            doi = self._find_doi(first_page_text)

        return PDFMetadata(
            filename=filename,
            title=title,
            authors=authors,
            doi=doi,
            num_pages=doc.page_count,
            file_hash=file_hash,
        )

    def _find_doi(self, text: str) -> str:
        """Find DOI in text using pattern matching."""
        import re
        doi_pattern = r'10\.\d{4,9}/[-._;()/:A-Z0-9]+'
        match = re.search(doi_pattern, text, re.IGNORECASE)
        return match.group(0) if match else ""

    def _extract_figures(self, doc: fitz.Document, doc_id: str) -> list:
        """
        Extract all figures/images from the PDF.
        
        Implements rule-based segmentation for multi-panel figures:
        - Images larger than min_figure_size are kept
        - Multi-panel detection via whitespace/grid analysis
        """
        figures = []
        figure_count = 0

        for page_num in range(doc.page_count):
            page = doc[page_num]
            image_list = page.get_images(full=True)

            for img_index, img_info in enumerate(image_list):
                xref = img_info[0]

                try:
                    base_image = doc.extract_image(xref)
                    if base_image is None:
                        continue

                    image_bytes = base_image["image"]
                    image_ext = base_image.get("ext", "png")
                    width = base_image.get("width", 0)
                    height = base_image.get("height", 0)

                    # Filter small images (icons, decorations)
                    if width < self.min_figure_size or height < self.min_figure_size:
                        continue

                    figure_count += 1
                    fig_id = f"{doc_id}_fig_{figure_count:03d}"
                    fig_filename = f"{fig_id}.{image_ext}"
                    fig_path = self.figures_dir / fig_filename

                    with open(fig_path, "wb") as f:
                        f.write(image_bytes)

                    # Attempt to find caption near the figure
                    caption = self._find_figure_caption(page, page_num)

                    # Segment multi-panel figures
                    panels = self._segment_panels(image_bytes, fig_id)

                    figure = ExtractedFigure(
                        figure_id=fig_id,
                        page_number=page_num + 1,
                        bbox=(0, 0, width, height),
                        image_path=str(fig_path),
                        caption=caption,
                        width=width,
                        height=height,
                        panels=panels,
                    )
                    figures.append(figure)

                except Exception as e:
                    logger.warning(f"Failed to extract image xref={xref} on page {page_num + 1}: {e}")

        return figures

    def _segment_panels(self, image_bytes: bytes, fig_id: str) -> list:
        """
        Segment multi-panel figures using rule-based whitespace analysis.
        
        Detects horizontal and vertical whitespace bands to split
        composite figures into individual panels.
        """
        try:
            img = Image.open(io.BytesIO(image_bytes))
            img_array = img.convert("L")  # Grayscale
            width, height = img.size

            if width < 200 or height < 200:
                return []

            import numpy as np
            pixels = np.array(img_array)

            # Detect horizontal whitespace bands (rows that are mostly white)
            row_means = np.mean(pixels, axis=1)
            h_splits = self._find_split_lines(row_means, threshold=240, min_gap=20)

            # Detect vertical whitespace bands
            col_means = np.mean(pixels, axis=0)
            v_splits = self._find_split_lines(col_means, threshold=240, min_gap=20)

            panels = []
            h_regions = self._splits_to_regions(h_splits, height)
            v_regions = self._splits_to_regions(v_splits, width)

            if len(h_regions) <= 1 and len(v_regions) <= 1:
                return []  # Single panel

            panel_count = 0
            for y0, y1 in h_regions:
                for x0, x1 in v_regions:
                    if (x1 - x0) < self.min_figure_size or (y1 - y0) < self.min_figure_size:
                        continue
                    panel_count += 1
                    panel_img = img.crop((x0, y0, x1, y1))
                    panel_path = self.figures_dir / f"{fig_id}_panel_{panel_count:02d}.png"
                    panel_img.save(str(panel_path))
                    panels.append({
                        "panel_id": f"{fig_id}_panel_{panel_count:02d}",
                        "bbox": [x0, y0, x1, y1],
                        "path": str(panel_path),
                    })

            logger.debug(f"Segmented {fig_id} into {len(panels)} panels")
            return panels

        except Exception as e:
            logger.warning(f"Panel segmentation failed for {fig_id}: {e}")
            return []

    def _find_split_lines(self, means, threshold: int = 240, min_gap: int = 20) -> list:
        """Find positions where whitespace bands occur."""
        import numpy as np
        white_mask = means > threshold
        splits = []
        in_gap = False
        gap_start = 0

        for i, is_white in enumerate(white_mask):
            if is_white and not in_gap:
                gap_start = i
                in_gap = True
            elif not is_white and in_gap:
                if i - gap_start >= min_gap:
                    splits.append((gap_start, i))
                in_gap = False

        return splits

    def _splits_to_regions(self, splits: list, total_size: int) -> list:
        """Convert split positions to region boundaries."""
        if not splits:
            return [(0, total_size)]

        regions = []
        prev_end = 0
        for start, end in splits:
            if start > prev_end:
                regions.append((prev_end, start))
            prev_end = end
        if prev_end < total_size:
            regions.append((prev_end, total_size))

        return regions

    def _find_figure_caption(self, page, page_num: int) -> str:
        """
        Attempt to find figure captions on the page.
        Looks for text blocks starting with 'Fig.' or 'Figure'.
        """
        blocks = page.get_text("blocks")
        captions = []

        for block in blocks:
            if len(block) >= 5:
                text = block[4].strip()
                if text.lower().startswith(("fig.", "figure")):
                    captions.append(text)

        return " | ".join(captions) if captions else ""

    def _extract_text(self, doc: fitz.Document, doc_id: str) -> list:
        """
        Extract all text blocks from the PDF, categorized by type.
        """
        text_blocks = []
        block_count = 0

        for page_num in range(doc.page_count):
            page = doc[page_num]
            blocks = page.get_text("dict")["blocks"]

            for block in blocks:
                if block["type"] != 0:  # Skip image blocks
                    continue

                lines = block.get("lines", [])
                full_text = ""
                for line in lines:
                    spans = line.get("spans", [])
                    line_text = "".join(span["text"] for span in spans)
                    full_text += line_text + " "

                full_text = full_text.strip()
                if not full_text or len(full_text) < 10:
                    continue

                block_count += 1
                block_type = self._classify_block_type(full_text, block, lines)

                text_block = ExtractedText(
                    text_id=f"{doc_id}_text_{block_count:04d}",
                    page_number=page_num + 1,
                    content=full_text,
                    block_type=block_type,
                    bbox=(block["bbox"][0], block["bbox"][1], block["bbox"][2], block["bbox"][3]),
                )
                text_blocks.append(text_block)

        return text_blocks

    def _classify_block_type(self, text: str, block: dict, lines: list) -> str:
        """Rule-based classification of text block type."""
        text_lower = text.lower()

        if text_lower.startswith(("fig.", "figure")):
            return "caption"
        if text_lower.startswith(("table")):
            return "table_text"
        if text_lower.startswith(("abstract")):
            return "abstract"

        # Check font size for headings
        if lines:
            spans = lines[0].get("spans", [])
            if spans:
                font_size = spans[0].get("size", 10)
                if font_size > 12:
                    return "heading"

        return "paragraph"


# ─── Convenience function ─────────────────────────────────────────────────────
def extract_from_pdf(pdf_path: str, output_dir: str = "./data/output", **kwargs) -> dict:
    """
    Convenience function to extract data from a single PDF.
    
    Args:
        pdf_path: Path to the PDF file.
        output_dir: Directory to save extracted data.
        
    Returns:
        Dictionary with metadata, figures, and text blocks.
    """
    extractor = PDFExtractor(output_dir=Path(output_dir), **kwargs)
    return extractor.extract(pdf_path)
