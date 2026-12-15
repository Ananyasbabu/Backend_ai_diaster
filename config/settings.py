"""Environment-driven configuration for the Flask application."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]

# Load backend/.env before reading configuration values.
load_dotenv(BASE_DIR / ".env")


def _csv_env(name, default):
    return [
        item.strip()
        for item in os.getenv(name, default).split(",")
        if item.strip()
    ]


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key")
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-jwt-secret")
    JWT_EXPIRY_HOURS = int(os.getenv("JWT_EXPIRY_HOURS", "24"))

    MONGO_URI = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017/")
    MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "disaster_response")

    CORS_ORIGINS = _csv_env("CORS_ORIGINS", "http://localhost:5173")
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", str(BASE_DIR / "uploads"))
    MAX_CONTENT_LENGTH = int(
        os.getenv("MAX_CONTENT_LENGTH", str(16 * 1024 * 1024))
    )
    JSON_SORT_KEYS = False


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False

    @classmethod
    def validate(cls):
        missing = [
            key
            for key in ("SECRET_KEY", "JWT_SECRET_KEY", "MONGO_URI")
            if not os.getenv(key)
        ]

        if missing:
            raise RuntimeError(
                "Missing required production environment variable(s): "
                + ", ".join(missing)
            )

        if any(
            value in {"dev-secret-key", "dev-jwt-secret", None, ""}
            for value in (
                os.getenv("SECRET_KEY"),
                os.getenv("JWT_SECRET_KEY"),
            )
        ):
            raise RuntimeError(
                "Strong production SECRET_KEY and JWT_SECRET_KEY values are required."
            )


def get_config():
    env = os.getenv(
        "FLASK_ENV",
        os.getenv("APP_ENV", "development"),
    ).strip().lower()

    if env == "production":
        ProductionConfig.validate()
        return ProductionConfig

    return DevelopmentConfig
