"""WSGI entry point. Use `gunicorn run:app` in production."""
import os
from dotenv import load_dotenv

# Load local .env before importing configuration. In deployment, environment
# variables supplied by the platform take precedence.
load_dotenv()

from app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=app.config.get("DEBUG", False),
        use_reloader=False,
    )
