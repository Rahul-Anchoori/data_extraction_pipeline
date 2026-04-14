"""
Table Extraction Module

Extracts tables from XML/HTML files and PDF documents.
- XML/HTML tables are parsed using BeautifulSoup/lxml
- PDF tables use pdfplumber for detection and extraction
Reference: Evaluation metrics summarized in Table 2 of the paper.
"""

import json
import csv
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
from loguru import logger

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

import pandas as pd


@dataclass
class ExtractedTable:
    """Represents a table extracted from a document."""
    table_id: str
    source_file: str
    page_number: int = 0
    headers: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    num_rows: int = 0
    num_cols: int = 0
    caption: str = ""
    raw_html: str = ""


class TableExtractor:
    """
    Extracts tables from XML/HTML and PDF documents.
    
    XML/HTML: Parsed using BeautifulSoup with lxml backend.
    PDF: Parsed using pdfplumber for table detection and extraction.
    """

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.tables_dir = self.output_dir / "tables"
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"TableExtractor initialized | output_dir={output_dir}")

    def extract_from_html(self, html_path: str) -> list:
        """
        Extract tables from an XML/HTML file.
        
        Args:
            html_path: Path to the HTML/XML file.
            
        Returns:
            List of ExtractedTable objects.
        """
        if BeautifulSoup is None:
            logger.error("BeautifulSoup not installed. Run: pip install beautifulsoup4 lxml")
            return []

        html_path = Path(html_path)
        if not html_path.exists():
            raise FileNotFoundError(f"File not found: {html_path}")

        logger.info(f"Extracting tables from HTML/XML: {html_path.name}")

        with open(html_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        soup = BeautifulSoup(content, "lxml")
        html_tables = soup.find_all("table")

        tables = []
        for idx, html_table in enumerate(html_tables, 1):
            table = self._parse_html_table(html_table, html_path.stem, idx)
            if table and table.num_rows > 0:
                tables.append(table)
                self._save_table_csv(table)

        logger.info(f"Extracted {len(tables)} tables from {html_path.name}")
        return tables

    def extract_from_pdf(self, pdf_path: str) -> list:
        """
        Extract tables from a PDF file using pdfplumber.
        
        Args:
            pdf_path: Path to the PDF file.
            
        Returns:
            List of ExtractedTable objects.
        """
        if pdfplumber is None:
            logger.error("pdfplumber not installed. Run: pip install pdfplumber")
            return []

        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Extracting tables from PDF: {pdf_path.name}")

        tables = []
        table_count = 0

        with pdfplumber.open(str(pdf_path)) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                page_tables = page.extract_tables()

                for tbl in page_tables:
                    if not tbl or len(tbl) < 2:
                        continue

                    table_count += 1
                    table_id = f"{pdf_path.stem}_table_{table_count:03d}"

                    # First row as headers
                    headers = [str(cell).strip() if cell else "" for cell in tbl[0]]
                    rows = []
                    for row in tbl[1:]:
                        cleaned_row = [str(cell).strip() if cell else "" for cell in row]
                        rows.append(cleaned_row)

                    table = ExtractedTable(
                        table_id=table_id,
                        source_file=pdf_path.name,
                        page_number=page_num,
                        headers=headers,
                        rows=rows,
                        num_rows=len(rows),
                        num_cols=len(headers),
                    )
                    tables.append(table)
                    self._save_table_csv(table)

        logger.info(f"Extracted {len(tables)} tables from PDF {pdf_path.name}")
        return tables

    def _parse_html_table(self, html_table, doc_id: str, table_index: int) -> Optional[ExtractedTable]:
        """Parse a single HTML <table> element into an ExtractedTable."""
        try:
            table_id = f"{doc_id}_table_{table_index:03d}"

            # Find caption
            caption_tag = html_table.find("caption")
            caption = caption_tag.get_text(strip=True) if caption_tag else ""

            # Extract headers
            headers = []
            thead = html_table.find("thead")
            if thead:
                header_row = thead.find("tr")
                if header_row:
                    headers = [th.get_text(strip=True) for th in header_row.find_all(["th", "td"])]

            # Extract rows
            rows = []
            tbody = html_table.find("tbody") or html_table
            for tr in tbody.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                if cells:
                    # If no headers yet, use the first row
                    if not headers:
                        headers = cells
                    else:
                        rows.append(cells)

            return ExtractedTable(
                table_id=table_id,
                source_file=doc_id,
                headers=headers,
                rows=rows,
                num_rows=len(rows),
                num_cols=len(headers),
                caption=caption,
                raw_html=str(html_table)[:2000],
            )

        except Exception as e:
            logger.warning(f"Failed to parse HTML table {table_index}: {e}")
            return None

    def _save_table_csv(self, table: ExtractedTable):
        """Save extracted table as CSV file."""
        csv_path = self.tables_dir / f"{table.table_id}.csv"
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if table.headers:
                    writer.writerow(table.headers)
                writer.writerows(table.rows)
            logger.debug(f"Saved table: {csv_path.name}")
        except Exception as e:
            logger.warning(f"Failed to save table CSV {table.table_id}: {e}")

    def save_all_tables_json(self, tables: list, output_file: str = None):
        """Save all extracted tables to a single JSON file."""
        if output_file is None:
            output_file = self.tables_dir / "all_tables.json"

        data = [asdict(t) for t in tables]
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(tables)} tables to {output_file}")
