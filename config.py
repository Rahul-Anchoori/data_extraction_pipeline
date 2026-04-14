"""
Configuration settings for the Data Extraction Pipeline.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
TEXT_DIR = OUTPUT_DIR / "text"
DATABASE_DIR = DATA_DIR / "database"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories
for d in [INPUT_DIR, OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, TEXT_DIR, DATABASE_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── OpenAI / GPT Settings ───────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GPT_MODEL = os.getenv("GPT_MODEL", "gpt-3.5-turbo")
GPT_MAX_TOKENS = int(os.getenv("GPT_MAX_TOKENS", "4096"))
GPT_TEMPERATURE = float(os.getenv("GPT_TEMPERATURE", "0.0"))

# ─── PDF Extraction ──────────────────────────────────────────────────────────
PDF_DPI = int(os.getenv("PDF_DPI", "300"))
FIGURE_MIN_SIZE = int(os.getenv("FIGURE_MIN_SIZE", "100"))  # minimum pixel dimension

# ─── Figure Classification ────────────────────────────────────────────────────
FIGURE_CLASSES = [
    "S-N curve",
    "epsilon-N curve",
    "da/dN-DeltaK curve",
    "microstructure",
    "specimen_geometry",
    "other"
]
CLASSIFICATION_CONFIDENCE_THRESHOLD = float(os.getenv("CLASSIFICATION_THRESHOLD", "0.7"))

# ─── Text Classification ─────────────────────────────────────────────────────
TEXT_CLASSES = [
    "abstract",
    "material_information",
    "processing_conditions",
    "testing_conditions",
    "mechanical_properties",
    "fatigue_data",
    "other"
]

# ─── Database ─────────────────────────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATABASE_DIR / 'fatigue_data.db'}")

# ─── Web Dashboard ────────────────────────────────────────────────────────────
DASHBOARD_HOST = os.getenv("DASHBOARD_HOST", "127.0.0.1")
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "5000"))
DASHBOARD_DEBUG = os.getenv("DASHBOARD_DEBUG", "True").lower() == "true"

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = LOGS_DIR / "pipeline.log"
