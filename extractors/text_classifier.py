"""
Text Extraction & Classification Module

Extracts and classifies text from scientific papers using:
- TEXTract-style parsing for structured extraction
- PDFDataExtractor for PDF-only articles
- Simple Transformers with RoBERTa for text classification
- Classifies into: abstract, material_info, processing, testing, mechanical_properties, fatigue_data

Reference: Text classification using Simple Transformers with RoBERTa (Robustly Optimized BERT).
"""

import json
import re
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
from loguru import logger

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

import pandas as pd


# ─── Text Classification Labels ──────────────────────────────────────────────
TEXT_LABELS = {
    0: "abstract",
    1: "material_information",
    2: "processing_conditions",
    3: "testing_conditions",
    4: "mechanical_properties",
    5: "fatigue_data",
    6: "other",
}

LABEL_TO_ID = {v: k for k, v in TEXT_LABELS.items()}


@dataclass
class ClassifiedText:
    """A text block with its classification result."""
    text_id: str
    content: str
    predicted_label: str
    confidence: float
    source_file: str = ""
    page_number: int = 0


class TextClassifier:
    """
    Classifies scientific text paragraphs using a transformer model (RoBERTa).
    
    For environments without GPU/transformers, falls back to rule-based classification.
    """

    def __init__(self, model_name: str = "roberta-base", use_gpu: bool = True):
        self.model_name = model_name
        self.device = "cpu"
        self.model = None
        self.tokenizer = None
        self.is_loaded = False

        if HAS_TRANSFORMERS and torch.cuda.is_available() and use_gpu:
            self.device = "cuda"

        logger.info(f"TextClassifier initialized | model={model_name} | device={self.device}")

    def load_model(self, model_path: str = None):
        """
        Load the classification model.
        
        Args:
            model_path: Path to a fine-tuned model. If None, uses the base model.
        """
        if not HAS_TRANSFORMERS:
            logger.warning("Transformers not installed. Using rule-based classification.")
            return

        try:
            path = model_path or self.model_name
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                path, num_labels=len(TEXT_LABELS)
            )
            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            logger.info(f"Model loaded: {path}")
        except Exception as e:
            logger.warning(f"Failed to load transformer model: {e}. Using rule-based fallback.")
            self.is_loaded = False

    def classify(self, text: str) -> tuple:
        """
        Classify a text paragraph.
        
        Args:
            text: The text to classify.
            
        Returns:
            Tuple of (label, confidence).
        """
        if self.is_loaded and self.model is not None:
            return self._classify_with_model(text)
        else:
            return self._classify_rule_based(text)

    def _classify_with_model(self, text: str) -> tuple:
        """Classify using the transformer model."""
        try:
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True,
                max_length=512, padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                confidence, predicted = torch.max(probs, dim=-1)

            label = TEXT_LABELS.get(predicted.item(), "other")
            return label, confidence.item()

        except Exception as e:
            logger.warning(f"Model classification failed: {e}. Falling back to rule-based.")
            return self._classify_rule_based(text)

    def _classify_rule_based(self, text: str) -> tuple:
        """
        Rule-based text classification fallback.
        Uses keyword matching to classify text paragraphs.
        """
        text_lower = text.lower()

        # Keyword dictionaries for each category
        rules = {
            "abstract": {
                "keywords": ["abstract", "summary", "this paper", "this study", "we present",
                           "this work", "in this paper", "investigated"],
                "weight": 1.0,
            },
            "material_information": {
                "keywords": ["alloy", "steel", "aluminum", "titanium", "composition",
                           "microstructure", "grain size", "chemical composition",
                           "material", "specimen", "wt%", "at%", "fe-", "ni-", "al-",
                           "copper", "brass", "inconel", "superalloy"],
                "weight": 1.0,
            },
            "processing_conditions": {
                "keywords": ["heat treatment", "annealing", "quenching", "tempering",
                           "cold rolling", "hot rolling", "forging", "casting",
                           "welding", "machining", "surface treatment", "shot peening",
                           "precipitation", "aging", "solution treatment", "sintering"],
                "weight": 1.0,
            },
            "testing_conditions": {
                "keywords": ["frequency", "r-ratio", "r =", "stress ratio",
                           "strain rate", "temperature", "environment", "loading",
                           "amplitude", "mean stress", "cyclic", "fatigue test",
                           "tension-tension", "tension-compression", "fully reversed",
                           "load ratio", "waveform", "servo-hydraulic"],
                "weight": 1.0,
            },
            "mechanical_properties": {
                "keywords": ["yield strength", "tensile strength", "elongation",
                           "hardness", "elastic modulus", "young's modulus",
                           "uts", "yts", "hv", "hrc", "poisson",
                           "fracture toughness", "impact energy", "ductility"],
                "weight": 1.0,
            },
            "fatigue_data": {
                "keywords": ["s-n curve", "s-n data", "fatigue life", "fatigue limit",
                           "endurance limit", "cycles to failure", "nf",
                           "crack growth", "da/dn", "stress intensity",
                           "delta k", "paris law", "basquin", "coffin-manson",
                           "epsilon-n", "strain-life", "wöhler", "woehler",
                           "crack propagation", "threshold"],
                "weight": 1.0,
            },
        }

        scores = {}
        for label, rule_info in rules.items():
            score = sum(1 for kw in rule_info["keywords"] if kw in text_lower)
            scores[label] = score * rule_info["weight"]

        if max(scores.values()) == 0:
            return "other", 0.3

        best_label = max(scores, key=scores.get)
        max_score = scores[best_label]
        total_keywords = len(rules[best_label]["keywords"])
        confidence = min(0.95, 0.4 + (max_score / total_keywords) * 0.55)

        return best_label, confidence

    def classify_batch(self, text_blocks: list) -> list:
        """
        Classify a batch of text blocks.
        
        Args:
            text_blocks: List of dicts with 'text_id', 'content', 'source_file', 'page_number'.
            
        Returns:
            List of ClassifiedText objects.
        """
        results = []
        for block in text_blocks:
            label, confidence = self.classify(block.get("content", ""))
            classified = ClassifiedText(
                text_id=block.get("text_id", ""),
                content=block.get("content", ""),
                predicted_label=label,
                confidence=confidence,
                source_file=block.get("source_file", ""),
                page_number=block.get("page_number", 0),
            )
            results.append(classified)

        label_counts = {}
        for r in results:
            label_counts[r.predicted_label] = label_counts.get(r.predicted_label, 0) + 1
        logger.info(f"Classification results: {label_counts}")

        return results


class TextExtractor:
    """
    Extracts structured text from scientific articles.
    Supports XML/HTML parsing (TEXTract-style) and plain text extraction.
    """

    def __init__(self):
        logger.info("TextExtractor initialized")

    def extract_from_xml(self, xml_path: str) -> list:
        """
        Extract structured text from XML/HTML scientific article.
        
        Parses sections like Abstract, Introduction, Methods, Results, etc.
        """
        from bs4 import BeautifulSoup

        xml_path = Path(xml_path)
        with open(xml_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        soup = BeautifulSoup(content, "lxml-xml" if xml_path.suffix == ".xml" else "lxml")

        sections = []
        
        # Extract abstract
        abstract = soup.find(["abstract", "div"], class_=re.compile(r"abstract", re.I))
        if abstract:
            sections.append({
                "section": "abstract",
                "content": abstract.get_text(separator=" ", strip=True),
            })

        # Extract body sections
        for section in soup.find_all(["sec", "section", "div"], class_=re.compile(r"section|sec", re.I)):
            title_tag = section.find(["title", "h1", "h2", "h3", "h4"])
            title = title_tag.get_text(strip=True) if title_tag else "untitled"
            
            paragraphs = section.find_all(["p", "para"])
            for para in paragraphs:
                text = para.get_text(separator=" ", strip=True)
                if len(text) > 20:
                    sections.append({
                        "section": title,
                        "content": text,
                    })

        # Fallback: extract all paragraphs
        if not sections:
            for para in soup.find_all("p"):
                text = para.get_text(separator=" ", strip=True)
                if len(text) > 20:
                    sections.append({
                        "section": "body",
                        "content": text,
                    })

        logger.info(f"Extracted {len(sections)} text sections from {xml_path.name}")
        return sections

    def extract_from_text(self, text: str) -> list:
        """
        Parse plain text into structured paragraphs.
        Splits on double newlines and section headers.
        """
        paragraphs = re.split(r'\n\s*\n', text)
        sections = []
        current_section = "body"

        for para in paragraphs:
            para = para.strip()
            if not para or len(para) < 20:
                continue

            # Detect section headers
            header_match = re.match(
                r'^(\d+\.?\s*)?(Abstract|Introduction|Methods|Materials|Results|'
                r'Discussion|Conclusion|References|Experimental)',
                para, re.IGNORECASE
            )
            if header_match:
                current_section = header_match.group(0).strip()

            sections.append({
                "section": current_section,
                "content": para,
            })

        return sections
