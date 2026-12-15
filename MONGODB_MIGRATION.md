# MongoDB-only backend migration notes

## What changed
- Removed Flask-SQLAlchemy initialization and SQLite `db.create_all()` calls.
- MongoDB is the configured persistence layer. Existing PyMongo collections and the MongoEngine `Shelter` document both use the same MongoDB database.
- MongoDB connection now fails fast if the database cannot be reached.
- Initializes collection indexes at app startup.
- Adds `mongoengine` to dependencies and removes the conflicting SQLAlchemy setup.
- Adds environment-driven production validation.
- Replaces the hard-coded admin password/token login with authentication against a seeded MongoDB admin account and JWT protection for admin endpoints.
- The archive intentionally excludes `.env`, `.venv`, `app.db`, and local upload files.

## Local setup
1. Install Python 3.11 or 3.12 (confirm compatibility of the ML dependencies for your deployment environment).
2. From this folder, create/activate a virtual environment.
3. Install dependencies: `pip install -r requirements.txt`.
4. Copy `.env.example` to `.env` and fill in local MongoDB settings and strong development secrets.
5. Run `python run.py`.
6. Check `GET /api/health`; it should report MongoDB as reachable.

## Seed an admin account
Set `MONGO_URI`, `MONGO_DB_NAME`, `ADMIN_EMAIL`, and `ADMIN_PASSWORD` in the environment or local `.env`, then run:
`python seeds/seed_admin.py`

Admin login now expects an email address (the UI may need to send its admin email rather than a hard-coded username). Admin endpoints require:
`Authorization: Bearer <JWT returned by /api/admin/login>`

## Production environment
Set `FLASK_ENV=production`, a strong unique `SECRET_KEY`, a different strong unique `JWT_SECRET_KEY`, `MONGO_URI`, `MONGO_DB_NAME`, and the production frontend origin in `CORS_ORIGINS`. Do not use development secrets. Deploy behind HTTPS using a production WSGI server, for example:
`gunicorn --workers 2 --bind 0.0.0.0:$PORT run:app`

The `uploads/` folder is local filesystem storage and may be ephemeral on hosting platforms. For production, use persistent object storage (for example S3 or equivalent) and serve files through controlled URLs. Do not rely on local uploads being shared across multiple app instances.

## Important migration limitation
This removes SQLite/SQLAlchemy from the backend code; it does not import any records from `app.db` into MongoDB. Your existing MongoDB data is not overwritten. Verify shelter counts and field formats in MongoDB before deploying. Existing `shelters` documents may have legacy field names, and any malformed `location` values may prevent geospatial index creation.

## Before public launch
Review and test all API flows and frontend compatibility. In particular:
- Admin login contract changed to email + password and admin routes now require a valid admin JWT.
- Disaster-risk outputs and evacuation routes are decision-support only; validate them with real-world data and emergency-management expertise before relying on them in a real incident.
- Review upload validation, rate limiting, logging, monitoring, and backups.
