"""
Web Dashboard Application

Flask-based web interface for the Fatigue Data Extraction Pipeline.
Provides:
- Dashboard overview with statistics
- Article management (upload, process, view)
- Fatigue data browser with filtering
- Figure gallery with classification results
- Data correction and verification interface
- Database export functionality
"""

import json
import os
import sys
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, render_template_string
from flask_cors import CORS
from loguru import logger
from werkzeug.utils import secure_filename

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    INPUT_DIR, OUTPUT_DIR, FIGURES_DIR, DATABASE_URL,
    DASHBOARD_HOST, DASHBOARD_PORT, DASHBOARD_DEBUG,
)
from database import DatabaseManager


def create_app():
    """Create and configure the Flask application."""
    app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"))
    CORS(app)
    app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100MB
    app.config["UPLOAD_FOLDER"] = str(INPUT_DIR)

    db = DatabaseManager(DATABASE_URL)

    # ─── Serve the main HTML page ─────────────────────────────────────────
    @app.route("/")
    def index():
        html_path = Path(__file__).parent / "static" / "index.html"
        if html_path.exists():
            return send_from_directory(str(html_path.parent), "index.html")
        return "<h1>Dashboard loading...</h1>", 200

    # ─── API: Statistics ──────────────────────────────────────────────────
    @app.route("/api/stats")
    def get_stats():
        try:
            stats = db.get_statistics()
            return jsonify({"status": "ok", "data": stats})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # ─── API: Articles ────────────────────────────────────────────────────
    @app.route("/api/articles")
    def get_articles():
        try:
            articles = db.get_all_articles()
            return jsonify({"status": "ok", "data": articles})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # ─── API: Fatigue Records ─────────────────────────────────────────────
    @app.route("/api/records")
    def get_records():
        try:
            filters = {}
            if request.args.get("data_type"):
                filters["data_type"] = request.args.get("data_type")
            if request.args.get("article_id"):
                filters["article_id"] = int(request.args.get("article_id"))
            if request.args.get("verified"):
                filters["verified"] = request.args.get("verified").lower() == "true"

            records = db.get_fatigue_records(filters)
            return jsonify({"status": "ok", "data": records, "count": len(records)})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # ─── API: Update Record ───────────────────────────────────────────────
    @app.route("/api/records/<int:record_id>", methods=["PUT"])
    def update_record(record_id):
        try:
            data = request.get_json()
            db.update_record(record_id, data)
            return jsonify({"status": "ok", "message": f"Record {record_id} updated"})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # ─── API: Verify Record ───────────────────────────────────────────────
    @app.route("/api/records/<int:record_id>/verify", methods=["POST"])
    def verify_record(record_id):
        try:
            data = request.get_json() or {}
            notes = data.get("notes", "")
            db.mark_verified(record_id, notes)
            return jsonify({"status": "ok", "message": f"Record {record_id} verified"})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # ─── API: Upload PDF ──────────────────────────────────────────────────
    @app.route("/api/upload", methods=["POST"])
    def upload_pdf():
        try:
            if "file" not in request.files:
                return jsonify({"status": "error", "message": "No file provided"}), 400

            file = request.files["file"]
            if file.filename == "":
                return jsonify({"status": "error", "message": "No file selected"}), 400

            if not file.filename.lower().endswith(".pdf"):
                return jsonify({"status": "error", "message": "Only PDF files accepted"}), 400

            filename = secure_filename(file.filename)
            filepath = Path(app.config["UPLOAD_FOLDER"]) / filename
            file.save(str(filepath))

            return jsonify({
                "status": "ok",
                "message": f"File '{filename}' uploaded successfully",
                "path": str(filepath),
            })
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # ─── API: Process PDF ─────────────────────────────────────────────────
    @app.route("/api/process", methods=["POST"])
    def process_pdf():
        try:
            data = request.get_json() or {}
            filepath = data.get("path", "")

            if not filepath or not Path(filepath).exists():
                return jsonify({"status": "error", "message": "File not found"}), 400

            from pipeline import ExtractionPipeline
            pipeline = ExtractionPipeline()
            result = pipeline.process_pdf(filepath)

            return jsonify({"status": "ok", "data": result})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # ─── API: Export Database ─────────────────────────────────────────────
    @app.route("/api/export")
    def export_database():
        try:
            export_dir = str(OUTPUT_DIR / "export")
            exported = db.export_to_csv(export_dir)
            return jsonify({"status": "ok", "data": exported})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # ─── API: Serve figures ───────────────────────────────────────────────
    @app.route("/api/figures/<path:filename>")
    def serve_figure(filename):
        return send_from_directory(str(FIGURES_DIR), filename)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host=DASHBOARD_HOST, port=DASHBOARD_PORT, debug=DASHBOARD_DEBUG)
