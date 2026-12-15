
"""Compatibility entry point for the Flask application."""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load the backend's .env before importing the app factory.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

from app import create_app

application = create_app()

if __name__ == "__main__":
    application.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=application.config.get("DEBUG", False),
    )
