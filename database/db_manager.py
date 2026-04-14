"""
Database Integration & Data Correction Module

Constructs the fatigue database by correlating:
- Material information (from text extraction)
- Processing and testing conditions
- Mechanical properties
- Fatigue data extracted from figures and text

Handles:
- Data entry linking across figures, text, and tables
- Single-value assignment per article for non-varying parameters
- Manual correction flagging for quality assurance
- Sampling strategy for quality control

Reference: Database integration requires correlation of fatigue data from figures
with material information, processing/testing conditions, and mechanical properties.
"""

import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Boolean,
    Text, DateTime, ForeignKey, JSON, UniqueConstraint
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
import pandas as pd


Base = declarative_base()


# ─── Database Models ──────────────────────────────────────────────────────────

class Article(Base):
    """A scientific article source."""
    __tablename__ = "articles"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(500), nullable=False)
    title = Column(Text, default="")
    authors = Column(Text, default="")  # JSON list
    doi = Column(String(200), default="")
    year = Column(Integer, nullable=True)
    journal = Column(String(500), default="")
    file_hash = Column(String(64), default="")
    num_pages = Column(Integer, default=0)
    processed_at = Column(DateTime, default=datetime.utcnow)
    status = Column(String(50), default="processed")  # processed, reviewed, corrected
    notes = Column(Text, default="")

    # Relationships
    materials = relationship("Material", back_populates="article", cascade="all, delete-orphan")
    fatigue_records = relationship("FatigueRecord", back_populates="article", cascade="all, delete-orphan")
    figures = relationship("FigureRecord", back_populates="article", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Article(id={self.id}, doi='{self.doi}', title='{self.title[:50]}')>"


class Material(Base):
    """Material information extracted from an article."""
    __tablename__ = "materials"

    id = Column(Integer, primary_key=True, autoincrement=True)
    article_id = Column(Integer, ForeignKey("articles.id"), nullable=False)
    name = Column(String(200), nullable=False)
    composition = Column(String(500), default="")
    condition = Column(String(200), default="")  # heat treatment, processing
    microstructure = Column(Text, default="")
    grain_size = Column(String(100), default="")
    
    # Mechanical properties
    yield_strength = Column(Float, nullable=True)  # MPa
    tensile_strength = Column(Float, nullable=True)  # MPa
    elongation = Column(Float, nullable=True)  # %
    hardness = Column(String(100), default="")  # value + unit
    elastic_modulus = Column(Float, nullable=True)  # GPa
    poisson_ratio = Column(Float, nullable=True)
    fracture_toughness = Column(Float, nullable=True)  # MPa√m

    # Data quality
    source_type = Column(String(50), default="automated")  # automated, manual
    verified = Column(Boolean, default=False)
    correction_notes = Column(Text, default="")

    article = relationship("Article", back_populates="materials")
    fatigue_records = relationship("FatigueRecord", back_populates="material", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Material(id={self.id}, name='{self.name}')>"


class FatigueRecord(Base):
    """Individual fatigue data record (S-N, ε-N, or da/dN-ΔK)."""
    __tablename__ = "fatigue_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    article_id = Column(Integer, ForeignKey("articles.id"), nullable=False)
    material_id = Column(Integer, ForeignKey("materials.id"), nullable=True)
    
    # Data type
    data_type = Column(String(50), nullable=False)  # S-N, epsilon-N, da/dN-DeltaK

    # Testing conditions
    test_type = Column(String(100), default="")  # axial, rotating bending, etc.
    frequency = Column(Float, nullable=True)  # Hz
    r_ratio = Column(Float, nullable=True)
    temperature = Column(Float, nullable=True)  # °C
    environment = Column(String(200), default="")  # air, vacuum, corrosive
    waveform = Column(String(100), default="")
    mean_stress = Column(Float, nullable=True)  # MPa
    specimen_type = Column(String(200), default="")
    surface_condition = Column(String(200), default="")

    # S-N data
    stress_amplitude = Column(Float, nullable=True)  # MPa
    stress_max = Column(Float, nullable=True)  # MPa
    cycles_to_failure = Column(Float, nullable=True)
    fatigue_limit = Column(Float, nullable=True)  # MPa
    run_out = Column(Boolean, default=False)

    # ε-N data
    strain_amplitude = Column(Float, nullable=True)
    strain_total = Column(Float, nullable=True)
    elastic_strain = Column(Float, nullable=True)
    plastic_strain = Column(Float, nullable=True)

    # da/dN-ΔK data
    crack_growth_rate = Column(Float, nullable=True)  # m/cycle
    stress_intensity_range = Column(Float, nullable=True)  # MPa√m
    delta_k_threshold = Column(Float, nullable=True)  # MPa√m
    paris_c = Column(Float, nullable=True)
    paris_m = Column(Float, nullable=True)

    # Source information
    source_figure = Column(String(200), default="")  # figure ID
    source_table = Column(String(200), default="")  # table ID
    source_text = Column(String(200), default="")  # text block ID
    extraction_method = Column(String(50), default="automated")  # automated, manual, gpt
    
    # Quality
    verified = Column(Boolean, default=False)
    confidence = Column(Float, default=0.0)
    correction_notes = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)

    article = relationship("Article", back_populates="fatigue_records")
    material = relationship("Material", back_populates="fatigue_records")

    def __repr__(self):
        return f"<FatigueRecord(id={self.id}, type='{self.data_type}')>"


class FigureRecord(Base):
    """Record of an extracted and classified figure."""
    __tablename__ = "figure_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    article_id = Column(Integer, ForeignKey("articles.id"), nullable=False)
    figure_id = Column(String(200), nullable=False)
    image_path = Column(String(500), default="")
    page_number = Column(Integer, default=0)
    caption = Column(Text, default="")
    classification = Column(String(100), default="")
    confidence = Column(Float, default=0.0)
    width = Column(Integer, default=0)
    height = Column(Integer, default=0)
    num_panels = Column(Integer, default=0)
    panels_json = Column(Text, default="[]")

    article = relationship("Article", back_populates="figures")

    def __repr__(self):
        return f"<FigureRecord(id={self.id}, class='{self.classification}')>"


# ─── Database Manager ─────────────────────────────────────────────────────────

class DatabaseManager:
    """
    Manages the fatigue database: creation, insertion, querying, and export.
    
    Handles data integration by correlating fatigue data from figures
    with material information, processing/testing conditions, and
    mechanical properties extracted from text and tables.
    """

    def __init__(self, database_url: str):
        self.engine = create_engine(database_url, echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        logger.info(f"DatabaseManager initialized | url={database_url}")

    def get_session(self):
        """Get a new database session."""
        return self.Session()

    # ─── Article Operations ───────────────────────────────────────────────

    def add_article(self, metadata: dict) -> int:
        """Add a new article to the database. Returns article ID."""
        session = self.get_session()
        try:
            article = Article(
                filename=metadata.get("filename", ""),
                title=metadata.get("title", ""),
                authors=json.dumps(metadata.get("authors", [])),
                doi=metadata.get("doi", ""),
                year=metadata.get("year"),
                journal=metadata.get("journal", ""),
                file_hash=metadata.get("file_hash", ""),
                num_pages=metadata.get("num_pages", 0),
            )
            session.add(article)
            session.commit()
            article_id = article.id
            logger.info(f"Added article: id={article_id} | {metadata.get('filename', '')}")
            return article_id
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to add article: {e}")
            raise
        finally:
            session.close()

    # ─── Material Operations ──────────────────────────────────────────────

    def add_material(self, article_id: int, material_data: dict) -> int:
        """Add material information linked to an article."""
        session = self.get_session()
        try:
            material = Material(
                article_id=article_id,
                name=material_data.get("name", ""),
                composition=material_data.get("composition", ""),
                condition=material_data.get("condition", ""),
                yield_strength=material_data.get("yield_strength"),
                tensile_strength=material_data.get("tensile_strength"),
                elongation=material_data.get("elongation"),
                hardness=material_data.get("hardness", ""),
                elastic_modulus=material_data.get("elastic_modulus"),
                source_type=material_data.get("source_type", "automated"),
            )
            session.add(material)
            session.commit()
            material_id = material.id
            logger.debug(f"Added material: id={material_id} | {material_data.get('name', '')}")
            return material_id
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to add material: {e}")
            raise
        finally:
            session.close()

    # ─── Fatigue Record Operations ────────────────────────────────────────

    def add_fatigue_record(self, article_id: int, record_data: dict,
                           material_id: int = None) -> int:
        """Add a fatigue data record."""
        session = self.get_session()
        try:
            record = FatigueRecord(
                article_id=article_id,
                material_id=material_id,
                data_type=record_data.get("data_type", ""),
                test_type=record_data.get("test_type", ""),
                frequency=record_data.get("frequency"),
                r_ratio=record_data.get("r_ratio"),
                temperature=record_data.get("temperature"),
                environment=record_data.get("environment", ""),
                waveform=record_data.get("waveform", ""),
                stress_amplitude=record_data.get("stress_amplitude"),
                cycles_to_failure=record_data.get("cycles_to_failure"),
                fatigue_limit=record_data.get("fatigue_limit"),
                run_out=record_data.get("run_out", False),
                strain_amplitude=record_data.get("strain_amplitude"),
                crack_growth_rate=record_data.get("crack_growth_rate"),
                stress_intensity_range=record_data.get("stress_intensity_range"),
                delta_k_threshold=record_data.get("delta_k_threshold"),
                paris_c=record_data.get("paris_c"),
                paris_m=record_data.get("paris_m"),
                source_figure=record_data.get("source_figure", ""),
                source_table=record_data.get("source_table", ""),
                source_text=record_data.get("source_text", ""),
                extraction_method=record_data.get("extraction_method", "automated"),
                confidence=record_data.get("confidence", 0.0),
            )
            session.add(record)
            session.commit()
            record_id = record.id
            return record_id
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to add fatigue record: {e}")
            raise
        finally:
            session.close()

    # ─── Figure Operations ────────────────────────────────────────────────

    def add_figure(self, article_id: int, figure_data: dict) -> int:
        """Add a figure record."""
        session = self.get_session()
        try:
            figure = FigureRecord(
                article_id=article_id,
                figure_id=figure_data.get("figure_id", ""),
                image_path=figure_data.get("image_path", ""),
                page_number=figure_data.get("page_number", 0),
                caption=figure_data.get("caption", ""),
                classification=figure_data.get("classification", ""),
                confidence=figure_data.get("confidence", 0.0),
                width=figure_data.get("width", 0),
                height=figure_data.get("height", 0),
                num_panels=len(figure_data.get("panels", [])),
                panels_json=json.dumps(figure_data.get("panels", [])),
            )
            session.add(figure)
            session.commit()
            return figure.id
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to add figure: {e}")
            raise
        finally:
            session.close()

    # ─── Query Operations ─────────────────────────────────────────────────

    def get_statistics(self) -> dict:
        """Get database statistics."""
        session = self.get_session()
        try:
            stats = {
                "total_articles": session.query(Article).count(),
                "total_materials": session.query(Material).count(),
                "total_fatigue_records": session.query(FatigueRecord).count(),
                "total_figures": session.query(FigureRecord).count(),
                "records_by_type": {},
                "records_by_method": {},
                "verified_records": session.query(FatigueRecord).filter(
                    FatigueRecord.verified == True
                ).count(),
                "figure_classifications": {},
            }

            # Records by data type
            for record in session.query(
                FatigueRecord.data_type,
                # Use func.count for grouping
            ).distinct():
                dtype = record[0]
                count = session.query(FatigueRecord).filter(
                    FatigueRecord.data_type == dtype
                ).count()
                stats["records_by_type"][dtype] = count

            # Records by extraction method
            for record in session.query(FatigueRecord.extraction_method).distinct():
                method = record[0]
                count = session.query(FatigueRecord).filter(
                    FatigueRecord.extraction_method == method
                ).count()
                stats["records_by_method"][method] = count

            # Figure classifications
            for fig in session.query(FigureRecord.classification).distinct():
                cls = fig[0]
                count = session.query(FigureRecord).filter(
                    FigureRecord.classification == cls
                ).count()
                stats["figure_classifications"][cls] = count

            return stats
        finally:
            session.close()

    def get_all_articles(self) -> list:
        """Get all articles as dictionaries."""
        session = self.get_session()
        try:
            articles = session.query(Article).all()
            return [{
                "id": a.id,
                "filename": a.filename,
                "title": a.title,
                "doi": a.doi,
                "year": a.year,
                "num_pages": a.num_pages,
                "status": a.status,
                "processed_at": a.processed_at.isoformat() if a.processed_at else "",
                "num_materials": len(a.materials),
                "num_fatigue_records": len(a.fatigue_records),
                "num_figures": len(a.figures),
            } for a in articles]
        finally:
            session.close()

    def get_fatigue_records(self, filters: dict = None) -> list:
        """Get fatigue records with optional filters."""
        session = self.get_session()
        try:
            query = session.query(FatigueRecord)

            if filters:
                if "data_type" in filters:
                    query = query.filter(FatigueRecord.data_type == filters["data_type"])
                if "material_id" in filters:
                    query = query.filter(FatigueRecord.material_id == filters["material_id"])
                if "article_id" in filters:
                    query = query.filter(FatigueRecord.article_id == filters["article_id"])
                if "verified" in filters:
                    query = query.filter(FatigueRecord.verified == filters["verified"])

            records = query.all()
            return [{
                "id": r.id,
                "article_id": r.article_id,
                "material_id": r.material_id,
                "data_type": r.data_type,
                "test_type": r.test_type,
                "frequency": r.frequency,
                "r_ratio": r.r_ratio,
                "temperature": r.temperature,
                "environment": r.environment,
                "stress_amplitude": r.stress_amplitude,
                "cycles_to_failure": r.cycles_to_failure,
                "fatigue_limit": r.fatigue_limit,
                "run_out": r.run_out,
                "strain_amplitude": r.strain_amplitude,
                "crack_growth_rate": r.crack_growth_rate,
                "stress_intensity_range": r.stress_intensity_range,
                "extraction_method": r.extraction_method,
                "confidence": r.confidence,
                "verified": r.verified,
                "source_figure": r.source_figure,
                "source_table": r.source_table,
            } for r in records]
        finally:
            session.close()

    def export_to_csv(self, output_dir: str) -> dict:
        """Export all database tables to CSV files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        exported = {}

        session = self.get_session()
        try:
            # Export articles
            articles = self.get_all_articles()
            if articles:
                df = pd.DataFrame(articles)
                path = output_dir / "articles.csv"
                df.to_csv(path, index=False)
                exported["articles"] = str(path)

            # Export fatigue records
            records = self.get_fatigue_records()
            if records:
                df = pd.DataFrame(records)
                path = output_dir / "fatigue_records.csv"
                df.to_csv(path, index=False)
                exported["fatigue_records"] = str(path)

            # Export materials
            materials = session.query(Material).all()
            if materials:
                data = [{
                    "id": m.id, "article_id": m.article_id,
                    "name": m.name, "composition": m.composition,
                    "condition": m.condition,
                    "yield_strength": m.yield_strength,
                    "tensile_strength": m.tensile_strength,
                    "elongation": m.elongation, "hardness": m.hardness,
                    "elastic_modulus": m.elastic_modulus,
                    "verified": m.verified,
                } for m in materials]
                df = pd.DataFrame(data)
                path = output_dir / "materials.csv"
                df.to_csv(path, index=False)
                exported["materials"] = str(path)

            logger.info(f"Exported {len(exported)} tables to {output_dir}")
            return exported
        finally:
            session.close()

    def mark_verified(self, record_id: int, notes: str = ""):
        """Mark a fatigue record as manually verified."""
        session = self.get_session()
        try:
            record = session.query(FatigueRecord).get(record_id)
            if record:
                record.verified = True
                record.correction_notes = notes
                session.commit()
                logger.debug(f"Marked record {record_id} as verified")
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to verify record: {e}")
        finally:
            session.close()

    def update_record(self, record_id: int, updates: dict):
        """Update a fatigue record with corrected values."""
        session = self.get_session()
        try:
            record = session.query(FatigueRecord).get(record_id)
            if record:
                for key, value in updates.items():
                    if hasattr(record, key):
                        setattr(record, key, value)
                record.correction_notes = updates.get(
                    "correction_notes",
                    f"Updated at {datetime.utcnow().isoformat()}"
                )
                session.commit()
                logger.debug(f"Updated record {record_id}")
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to update record: {e}")
        finally:
            session.close()
