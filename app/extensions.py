"""Shared Flask extensions and MongoDB connections.

PyMongo is used for collection-level operations. MongoEngine is used by the
existing Shelter document model. Both connect to the same configured MongoDB
database; neither creates or uses SQLite.
"""
from threading import RLock

from flask_bcrypt import Bcrypt
from mongoengine import connect, disconnect
from pymongo import MongoClient

bcrypt = Bcrypt()

_client = None
_db = None
_lock = RLock()


class MongoDB:
    """Small compatibility wrapper used by existing route modules."""
    def __init__(self):
        self.db = None


mongo = MongoDB()


def init_mongo(app):
    """Create and verify the shared MongoDB connection during app startup."""
    global _client, _db

    mongo_uri = app.config.get("MONGO_URI")
    db_name = app.config.get("MONGO_DB_NAME")

    if not mongo_uri:
        raise RuntimeError("MONGO_URI must be configured.")
    if not db_name:
        raise RuntimeError("MONGO_DB_NAME must be configured.")

    with _lock:
        # Reuse a live client for repeated app-factory calls in tests/dev.
        if _client is not None and _db is not None:
            try:
                _client.admin.command("ping")
                mongo.db = _db
                return _db
            except Exception:
                try:
                    _client.close()
                except Exception:
                    pass
                _client = None
                _db = None

        client = MongoClient(
            mongo_uri,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=10000,
            retryWrites=True,
        )
        try:
            client.admin.command("ping")
            database = client[db_name]
            # Ensure MongoEngine uses the same database and connection settings.
            disconnect(alias="default")
            connect(
                db=db_name,
                host=mongo_uri,
                alias="default",
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=10000,
                retryWrites=True,
            )
        except Exception:
            client.close()
            raise

        _client = client
        _db = database
        mongo.db = database
        app.logger.info("MongoDB connection established.")
        return database


def get_db():
    """Return the initialized PyMongo database."""
    if _db is None:
        raise RuntimeError("MongoDB is not initialized; call init_mongo(app) first.")
    return _db


def close_mongo():
    """Close connections, useful for test teardown and process shutdown."""
    global _client, _db
    with _lock:
        disconnect(alias="default")
        if _client is not None:
            _client.close()
        _client = None
        _db = None
        mongo.db = None
