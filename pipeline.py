"""
Main Pipeline Orchestrator

Coordinates the complete data extraction workflow:
1. PDF Processing → Extract figures, text, tables
2. Figure Classification → Classify fatigue figure types (ResNet)
3. Text Classification → Classify text paragraphs (RoBERTa)
4. GPT Extraction → Extract structured data from relevant paragraphs
5. Database Integration → Correlate and store all extracted data
6. Quality Control → Flag entries for manual verification
"""

import json
import sys
import time
from pathlib import Path
from loguru import logger

from config import (
    INPUT_DIR, OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, TEXT_DIR,
    DATABASE_DIR, LOGS_DIR, LOG_FILE, LOG_LEVEL,
    OPENAI_API_KEY, GPT_MODEL, GPT_MAX_TOKENS, GPT_TEMPERATURE,
    PDF_DPI, FIGURE_MIN_SIZE, CLASSIFICATION_CONFIDENCE_THRESHOLD,
    DATABASE_URL,
)
from extractors import (
    PDFExtractor, TableExtractor, TextClassifier,
    TextExtractor, GPTDataExtractor, FigureClassifier,
)
from database import DatabaseManager


# ─── Configure Logging ───────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stderr, level=LOG_LEVEL, format=(
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
    "<level>{message}</level>"
))
logger.add(str(LOG_FILE), level="DEBUG", rotation="10 MB", retention="7 days")


class ExtractionPipeline:
    """
    Orchestrates the complete fatigue data extraction pipeline.
    
    Workflow:
    ┌─────────────────────────────────┐
    │  1. PDF Processing (PyMuPDF)    │
    │     → Figures, Text, Metadata   │
    ├─────────────────────────────────┤
    │  2. Table Extraction            │
    │     → HTML/XML + PDF tables     │
    ├─────────────────────────────────┤
    │  3. Figure Classification       │
    │     → ResNet CNN                │
    ├─────────────────────────────────┤
    │  4. Text Classification         │
    │     → RoBERTa / Rule-based      │
    ├─────────────────────────────────┤
    │  5. GPT Data Extraction         │
    │     → Few-shot structured JSON  │
    ├─────────────────────────────────┤
    │  6. Database Integration        │
    │     → SQLite + Data Correlation │
    └─────────────────────────────────┘
    """

    def __init__(self):
        logger.info("=" * 60)
        logger.info("Initializing Fatigue Data Extraction Pipeline")
        logger.info("=" * 60)

        # Initialize extractors
        self.pdf_extractor = PDFExtractor(
            output_dir=OUTPUT_DIR, dpi=PDF_DPI, min_figure_size=FIGURE_MIN_SIZE
        )
        self.table_extractor = TableExtractor(output_dir=OUTPUT_DIR)
        self.text_classifier = TextClassifier()
        self.text_extractor = TextExtractor()
        self.figure_classifier = FigureClassifier()
        self.gpt_extractor = GPTDataExtractor(
            api_key=OPENAI_API_KEY,
            model=GPT_MODEL,
            max_tokens=GPT_MAX_TOKENS,
            temperature=GPT_TEMPERATURE,
        )

        # Initialize database
        self.db = DatabaseManager(DATABASE_URL)

        # Pipeline statistics
        self.stats = {
            "files_processed": 0,
            "figures_extracted": 0,
            "tables_extracted": 0,
            "text_blocks_classified": 0,
            "gpt_extractions": 0,
            "db_records_created": 0,
            "errors": [],
        }

        logger.info("Pipeline initialized successfully")

    def process_pdf(self, pdf_path: str) -> dict:
        """
        Process a single PDF through the complete pipeline.
        
        Args:
            pdf_path: Path to the PDF file.
            
        Returns:
            Dictionary with all extraction results and database IDs.
        """
        pdf_path = Path(pdf_path)
        logger.info(f"{'─' * 50}")
        logger.info(f"Processing: {pdf_path.name}")
        logger.info(f"{'─' * 50}")
        start_time = time.time()

        result = {
            "file": pdf_path.name,
            "status": "success",
            "article_id": None,
            "steps": {},
        }

        try:
            # ── Step 1: PDF Extraction ────────────────────────────────────
            logger.info("[Step 1/6] Extracting data from PDF...")
            extraction = self.pdf_extractor.extract(str(pdf_path))
            result["steps"]["pdf_extraction"] = {
                "figures": len(extraction.get("figures", [])),
                "text_blocks": len(extraction.get("text_blocks", [])),
            }
            self.stats["figures_extracted"] += len(extraction.get("figures", []))

            # ── Step 2: Table Extraction ──────────────────────────────────
            logger.info("[Step 2/6] Extracting tables...")
            tables = self.table_extractor.extract_from_pdf(str(pdf_path))
            result["steps"]["table_extraction"] = {"tables": len(tables)}
            self.stats["tables_extracted"] += len(tables)

            # ── Step 3: Figure Classification ─────────────────────────────
            logger.info("[Step 3/6] Classifying figures...")
            figure_paths = [
                f["image_path"] for f in extraction.get("figures", [])
                if f.get("image_path")
            ]
            fig_classifications = self.figure_classifier.classify_batch(figure_paths)

            # Update figures with classification results
            for fig, cls_result in zip(extraction.get("figures", []), fig_classifications):
                fig["classification"] = cls_result.predicted_class
                fig["confidence"] = cls_result.confidence

            result["steps"]["figure_classification"] = {
                "classified": len(fig_classifications),
            }

            # ── Step 4: Text Classification ───────────────────────────────
            logger.info("[Step 4/6] Classifying text blocks...")
            text_blocks = extraction.get("text_blocks", [])
            classified_texts = self.text_classifier.classify_batch(text_blocks)
            self.stats["text_blocks_classified"] += len(classified_texts)

            result["steps"]["text_classification"] = {
                "classified": len(classified_texts),
            }

            # ── Step 5: GPT Data Extraction ───────────────────────────────
            logger.info("[Step 5/6] GPT-based data extraction...")
            # Filter relevant paragraphs for GPT extraction
            relevant_texts = [
                ct for ct in classified_texts
                if ct.predicted_label in ("fatigue_data", "testing_conditions",
                                           "material_information", "mechanical_properties")
                and ct.confidence > 0.4
            ]

            gpt_results = []
            if relevant_texts and OPENAI_API_KEY:
                paragraphs = [ct.content for ct in relevant_texts]
                gpt_results = self.gpt_extractor.extract_batch(
                    paragraphs[:20], delay=1.0  # Limit to 20 paragraphs
                )
                self.stats["gpt_extractions"] += len(gpt_results)
            else:
                # Use rule-based extraction as fallback
                for ct in relevant_texts[:20]:
                    rule_result = self.gpt_extractor._extract_rule_based(ct.content)
                    gpt_results.append({
                        "paragraph_index": len(gpt_results) + 1,
                        "input_text": ct.content[:200],
                        "extracted_data": rule_result,
                    })

            result["steps"]["gpt_extraction"] = {
                "paragraphs_processed": len(gpt_results),
            }

            # ── Step 6: Database Integration ──────────────────────────────
            logger.info("[Step 6/6] Integrating into database...")
            article_id = self._integrate_to_database(
                extraction, tables, classified_texts,
                fig_classifications, gpt_results
            )
            result["article_id"] = article_id

            elapsed = time.time() - start_time
            result["elapsed_seconds"] = round(elapsed, 2)

            logger.info(f"✓ Processing complete | article_id={article_id} | {elapsed:.1f}s")
            self.stats["files_processed"] += 1

        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)
            self.stats["errors"].append({"file": pdf_path.name, "error": str(e)})
            logger.error(f"✗ Processing failed: {e}")

        return result

    def _integrate_to_database(self, extraction: dict, tables: list,
                                classified_texts: list, fig_classifications: list,
                                gpt_results: list) -> int:
        """Integrate all extracted data into the database."""
        metadata = extraction.get("metadata", {})

        # Add article
        article_id = self.db.add_article(metadata)

        # Add figures
        for fig_data, cls_result in zip(
            extraction.get("figures", []), fig_classifications
        ):
            fig_data["classification"] = cls_result.predicted_class
            fig_data["confidence"] = cls_result.confidence
            self.db.add_figure(article_id, fig_data)

        # Process GPT extraction results
        for gpt_result in gpt_results:
            extracted = gpt_result.get("extracted_data", {})
            if "error" in extracted or extracted.get("no_data"):
                continue

            # Add material if present
            material_id = None
            mat_data = extracted.get("material", {})
            if mat_data and mat_data.get("name"):
                # Merge with mechanical properties
                mech = extracted.get("mechanical_properties", {})
                mat_data.update({
                    "yield_strength": mech.get("yield_strength"),
                    "tensile_strength": mech.get("tensile_strength"),
                    "elongation": mech.get("elongation"),
                    "hardness": mech.get("hardness", ""),
                    "elastic_modulus": mech.get("elastic_modulus"),
                    "source_type": "gpt",
                })
                material_id = self.db.add_material(article_id, mat_data)

            # Add fatigue records
            fatigue = extracted.get("fatigue_data", {})
            testing = extracted.get("testing_conditions", {})
            if fatigue:
                record_data = {**testing, **fatigue, "extraction_method": "gpt"}
                self.db.add_fatigue_record(article_id, record_data, material_id)
                self.stats["db_records_created"] += 1

        return article_id

    def process_directory(self, input_dir: str = None) -> list:
        """
        Process all PDF files in a directory.
        
        Args:
            input_dir: Directory containing PDF files. Defaults to INPUT_DIR.
            
        Returns:
            List of processing results for each file.
        """
        input_dir = Path(input_dir) if input_dir else INPUT_DIR
        pdf_files = sorted(input_dir.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDF files found in {input_dir}")
            return []

        logger.info(f"Found {len(pdf_files)} PDF files to process")
        results = []

        for i, pdf_file in enumerate(pdf_files, 1):
            logger.info(f"[{i}/{len(pdf_files)}] Processing {pdf_file.name}")
            result = self.process_pdf(str(pdf_file))
            results.append(result)

        # Save batch results
        output_file = OUTPUT_DIR / "batch_results.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump({
                "results": results,
                "statistics": self.stats,
            }, f, indent=2, default=str)

        self._print_summary()
        return results

    def process_html_tables(self, input_dir: str = None) -> list:
        """Process all HTML/XML files for table extraction."""
        input_dir = Path(input_dir) if input_dir else INPUT_DIR
        html_files = list(input_dir.glob("*.html")) + list(input_dir.glob("*.xml"))

        all_tables = []
        for html_file in html_files:
            tables = self.table_extractor.extract_from_html(str(html_file))
            all_tables.extend(tables)

        if all_tables:
            self.table_extractor.save_all_tables_json(all_tables)

        return all_tables

    def _print_summary(self):
        """Print pipeline execution summary."""
        logger.info("=" * 60)
        logger.info("PIPELINE EXECUTION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"  Files processed:     {self.stats['files_processed']}")
        logger.info(f"  Figures extracted:    {self.stats['figures_extracted']}")
        logger.info(f"  Tables extracted:     {self.stats['tables_extracted']}")
        logger.info(f"  Text blocks classified: {self.stats['text_blocks_classified']}")
        logger.info(f"  GPT extractions:     {self.stats['gpt_extractions']}")
        logger.info(f"  DB records created:  {self.stats['db_records_created']}")
        logger.info(f"  Errors:              {len(self.stats['errors'])}")
        if self.stats["errors"]:
            for err in self.stats["errors"]:
                logger.error(f"    - {err['file']}: {err['error']}")
        logger.info("=" * 60)

    def get_database_stats(self) -> dict:
        """Get current database statistics."""
        return self.db.get_statistics()

    def export_database(self, output_dir: str = None) -> dict:
        """Export database to CSV files."""
        output_dir = output_dir or str(OUTPUT_DIR / "export")
        return self.db.export_to_csv(output_dir)


# ─── CLI Entry Point ─────────────────────────────────────────────────────────

def main():
    """Command-line entry point for the pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Fatigue Data Extraction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py --input ./papers/              Process all PDFs in directory
  python pipeline.py --file paper.pdf               Process a single PDF
  python pipeline.py --html ./html_articles/        Extract tables from HTML/XML
  python pipeline.py --export ./output/export/      Export database to CSV
  python pipeline.py --stats                        Show database statistics
        """
    )
    parser.add_argument("--input", "-i", help="Input directory with PDF files")
    parser.add_argument("--file", "-f", help="Single PDF file to process")
    parser.add_argument("--html", help="Directory with HTML/XML files for table extraction")
    parser.add_argument("--export", "-e", help="Export database to CSV in this directory")
    parser.add_argument("--stats", "-s", action="store_true", help="Show database statistics")
    parser.add_argument("--dashboard", "-d", action="store_true", help="Launch web dashboard")

    args = parser.parse_args()

    pipeline = ExtractionPipeline()

    if args.file:
        result = pipeline.process_pdf(args.file)
        print(json.dumps(result, indent=2, default=str))

    elif args.input:
        results = pipeline.process_directory(args.input)
        print(f"\nProcessed {len(results)} files")

    elif args.html:
        tables = pipeline.process_html_tables(args.html)
        print(f"\nExtracted {len(tables)} tables")

    elif args.export:
        exported = pipeline.export_database(args.export)
        print(f"\nExported: {json.dumps(exported, indent=2)}")

    elif args.stats:
        stats = pipeline.get_database_stats()
        print(json.dumps(stats, indent=2))

    elif args.dashboard:
        from dashboard.app import create_app
        app = create_app()
        app.run(host="127.0.0.1", port=5000, debug=True)

    else:
        # Default: process input directory
        results = pipeline.process_directory()
        print(f"\nProcessed {len(results)} files")


if __name__ == "__main__":
    main()
