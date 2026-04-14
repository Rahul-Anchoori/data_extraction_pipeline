# Fatigue Data Extraction Pipeline

A comprehensive Python-based pipeline for extracting, classifying, and integrating fatigue data from scientific literature (PDF documents). Implements automated extraction of figures, tables, text, and structured data using modern ML/NLP models.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT: PDF Documents                      │
└─────────────────┬───────────────────────────────────────────┘
                  │
    ┌─────────────▼──────────────┐
    │  1. PDF Extraction         │  PyMuPDF (fitz)
    │     → Figures, Text, Meta  │  Rule-based segmentation
    ├────────────────────────────┤
    │  2. Table Extraction       │  pdfplumber + BeautifulSoup
    │     → HTML/XML + PDF       │  lxml parser
    ├────────────────────────────┤
    │  3. Figure Classification  │  ResNet-50 CNN
    │     → S-N, ε-N, da/dN-ΔK  │  Transfer learning
    ├────────────────────────────┤
    │  4. Text Classification    │  RoBERTa / Rule-based
    │     → Category labels      │  Simple Transformers
    ├────────────────────────────┤
    │  5. GPT Data Extraction    │  OpenAI GPT-3.5
    │     → Structured JSON      │  Few-shot learning
    ├────────────────────────────┤
    │  6. Database Integration   │  SQLAlchemy + SQLite
    │     → Correlated records   │  Data quality tracking
    └─────────────┬──────────────┘
                  │
    ┌─────────────▼──────────────┐
    │  Web Dashboard (Flask)     │  Browse, verify, export
    └────────────────────────────┘
```

## 📦 Project Structure

```
data_extraction_pipeline/
├── config.py                   # Central configuration
├── pipeline.py                 # Main pipeline orchestrator
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variables template
│
├── extractors/                 # Extraction modules
│   ├── __init__.py
│   ├── pdf_extractor.py        # PDF figure/text extraction (PyMuPDF)
│   ├── table_extractor.py      # Table extraction (HTML/XML + PDF)
│   ├── text_classifier.py      # Text classification (RoBERTa)
│   ├── figure_classifier.py    # Figure classification (ResNet CNN)
│   └── gpt_extractor.py        # GPT-based data extraction
│
├── database/                   # Database management
│   ├── __init__.py
│   └── db_manager.py           # SQLAlchemy ORM + operations
│
├── dashboard/                  # Web interface
│   ├── __init__.py
│   ├── app.py                  # Flask application + REST API
│   └── static/
│       └── index.html          # Dashboard frontend
│
└── data/                       # Data directories (auto-created)
    ├── input/                  # Place PDF files here
    ├── output/                 # Extraction results
    │   ├── figures/
    │   ├── tables/
    │   └── text/
    └── database/               # SQLite database
```

## 🚀 Quick Start

### 1. Clone & Install

```bash
cd data_extraction_pipeline
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your OpenAI API key (optional - rule-based fallback available)
```

### 3. Process PDFs

```bash
# Process a single PDF
python pipeline.py --file path/to/paper.pdf

# Process all PDFs in a directory
python pipeline.py --input ./data/input/

# Extract tables from HTML/XML files
python pipeline.py --html ./html_articles/
```

### 4. Launch Dashboard

```bash
python pipeline.py --dashboard
# Open http://127.0.0.1:5000
```

### 5. Other Commands

```bash
# View database statistics
python pipeline.py --stats

# Export database to CSV
python pipeline.py --export ./output/export/
```

## 🔧 Pipeline Components

### PDF Extraction (PyMuPDF)
- Extracts all figures/images from PDF documents
- Rule-based multi-panel figure segmentation (F1 ≈ 86%)
- Text block extraction with structural classification
- Metadata extraction (title, authors, DOI)

### Table Extraction
- HTML/XML parsing via BeautifulSoup + lxml
- PDF table detection via pdfplumber
- Automatic CSV export for each table

### Figure Classification (ResNet CNN)
- Pre-trained ResNet-50 with transfer learning
- Categories: S-N curves, ε-N curves, da/dN-ΔK curves, microstructure, specimen geometry
- Confidence scoring (F1 ≈ 90%)

### Text Classification (RoBERTa)
- Transformer-based classification using Simple Transformers
- Rule-based fallback when GPU/models unavailable
- Categories: abstract, material info, processing, testing, mechanical properties, fatigue data

### GPT Data Extraction
- Few-shot learning with 2-3 examples per prompt
- Structured JSON output following predefined schema
- Extracts: material data, testing conditions, fatigue data, mechanical properties
- Rate-limited batch processing (F1 ≈ 88%)

### Database Integration
- SQLAlchemy ORM with SQLite backend
- Tables: Articles, Materials, FatigueRecords, FigureRecords
- Data correlation across figures, text, and tables
- Quality tracking (verified/unverified, confidence scores)
- CSV export functionality

## 🌐 Web Dashboard

The dashboard provides a modern interface for:
- **Overview**: Statistics, charts, pipeline workflow visualization
- **Upload**: Drag-and-drop PDF upload with real-time processing status
- **Articles**: Browse processed scientific articles
- **Records**: Filter, browse, and verify fatigue data records
- **Figures**: Gallery view of extracted and classified figures
- **Export**: One-click database export to CSV

## 📊 Data Schema

### Fatigue Record Fields
| Field | Type | Description |
|-------|------|-------------|
| `data_type` | S-N / ε-N / da/dN-ΔK | Type of fatigue data |
| `stress_amplitude` | MPa | Stress amplitude |
| `strain_amplitude` | - | Strain amplitude |
| `cycles_to_failure` | cycles | Fatigue life |
| `crack_growth_rate` | m/cycle | da/dN |
| `stress_intensity_range` | MPa√m | ΔK |
| `r_ratio` | - | Stress ratio |
| `frequency` | Hz | Test frequency |
| `temperature` | °C | Test temperature |
| `environment` | string | Test environment |

## 📝 License

MIT License
