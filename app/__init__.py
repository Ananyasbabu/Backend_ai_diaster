"""Flask application factory."""
import os

from flask import Flask, send_from_directory
from flask_cors import CORS

from config.settings import get_config
from app.extensions import bcrypt, init_mongo, mongo
from app.utils.db import init_collections

from app.routes.health import health_bp
from app.routes.auth import auth_bp
from app.routes.flood_routes import flood_bp
from app.routes.shelter_routes import shelter_bp
from app.routes.incident_routes import init_incident_routes
from app.routes.admin_routes import init_admin_routes
from app.routes.alert_routes import init_alert_routes


def create_app():
    """Build the Flask app and initialize its MongoDB-backed components."""
    app = Flask(__name__)
    app.config.from_object(get_config())

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    CORS(
        app,
        resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}},
        supports_credentials=False,
    )
    bcrypt.init_app(app)

    # Fail fast if MongoDB cannot be reached; don't start in a misleading
    # partially-working state.
    init_mongo(app)
    with app.app_context():
        init_collections()
        incident_bp = init_incident_routes(mongo.db)
        admin_bp = init_admin_routes(mongo.db)
        alert_bp = init_alert_routes(mongo.db)

    @app.route("/uploads/<path:filename>")
    @app.route("/api/uploads/<path:filename>")
    def serve_upload(filename):
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

    app.register_blueprint(health_bp)
    for blueprint in (
        auth_bp, flood_bp, incident_bp, admin_bp, alert_bp, shelter_bp
    ):
        app.register_blueprint(blueprint, url_prefix="/api")

    return app
