"""Audit-safe incident resolution archive helpers."""

import math
import os
from datetime import datetime, timedelta, timezone


MAX_PHOTO_AGE_HOURS = int(
    os.getenv("MAX_PHOTO_AGE_HOURS", "24")
)

MAX_LOCATION_DISTANCE_METERS = float(
    os.getenv("MAX_LOCATION_DISTANCE_METERS", "500")
)

CLOCK_SKEW_MINUTES = int(
    os.getenv("PHOTO_CLOCK_SKEW_MINUTES", "5")
)


def _parse_datetime_utc(value, *, require_timezone=False):
    """
    Parse a datetime and return it in UTC.

    Naive MongoDB timestamps created by this application are treated
    as UTC.

    Capture timestamps must include an explicit timezone because
    cv_service.py is expected to normalize EXIF timestamps to UTC.
    """
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(
                value.strip().replace("Z", "+00:00")
            )
        except ValueError:
            return None

    if not isinstance(value, datetime):
        return None

    if value.tzinfo is None:
        if require_timezone:
            return None

        value = value.replace(tzinfo=timezone.utc)

    try:
        return value.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def _distance_meters(lat1, lon1, lat2, lon2):
    """Calculate the Haversine distance between two GPS points."""

    values = (lat1, lon1, lat2, lon2)

    if any(value is None for value in values):
        raise ValueError(
            "All GPS coordinates are required."
        )

    try:
        lat1, lon1, lat2, lon2 = map(float, values)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "GPS coordinates must be valid numbers."
        ) from None

    if not (
        -90 <= lat1 <= 90
        and -90 <= lat2 <= 90
        and -180 <= lon1 <= 180
        and -180 <= lon2 <= 180
    ):
        raise ValueError(
            "Invalid GPS coordinate values."
        )

    earth_radius = 6_371_000

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)

    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1)
        * math.cos(phi2)
        * math.sin(delta_lambda / 2) ** 2
    )

    # Protect against floating-point rounding errors.
    a = max(0.0, min(1.0, a))

    return earth_radius * 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a),
    )


def _validate_resolution_evidence(incident, cv):
    """
    Independently validate resolution evidence before archiving.

    Required conditions:
      1. The photo's actual capture time must be verified.
      2. Demo file-modified timestamps cannot prove capture time.
      3. The photo must be within the allowed age limit.
      4. The photo must be captured after the incident was reported.
      5. The photo must contain valid GPS coordinates.
      6. Photo GPS must be within the permitted radius.
      7. The incident's reference coordinates must be available.

    GeoJSON incident coordinates are [longitude, latitude].
    cv_service.py returns photo_gps as {"lat": ..., "lon": ...}.
    """

    # ---------------------------------------------------------
    # 1. Reject demo timestamps as proof of actual capture time.
    # ---------------------------------------------------------
    capture_time_source = str(
        cv.get("capture_time_source") or ""
    ).strip().lower()

    demo_timestamp_sources = {
        "browser_file_last_modified_demo",
        "file_last_modified_demo",
        "demo_file_last_modified",
    }

    if (
        cv.get("capture_time_is_demo_fallback") is True
        or capture_time_source in demo_timestamp_sources
        or cv.get("reason") == "demo_timestamp_fallback"
    ):
        raise ValueError(
            "Resolution rejected: the timestamp is a demo "
            "file-modified time, not verified EXIF capture time."
        )

    # ---------------------------------------------------------
    # 2. Require explicit metadata verification flags.
    # ---------------------------------------------------------
    if cv.get("time_verified") is not True:
        raise ValueError(
            "Resolution rejected: the photo capture time "
            "is not verified."
        )

    if cv.get("location_verified") is not True:
        raise ValueError(
            "Resolution rejected: the photo location "
            "is not verified."
        )

    # ---------------------------------------------------------
    # 3. Validate the actual capture timestamp.
    # ---------------------------------------------------------
    captured_at = _parse_datetime_utc(
        cv.get("captured_at"),
        require_timezone=True,
    )

    if captured_at is None:
        raise ValueError(
            "Resolution rejected: a valid timezone-aware EXIF "
            "capture timestamp is required."
        )

    now = datetime.now(timezone.utc)

    if captured_at > now + timedelta(
        minutes=CLOCK_SKEW_MINUTES
    ):
        raise ValueError(
            "Resolution rejected: the photo capture time "
            "is in the future."
        )

    photo_age = now - captured_at

    if photo_age > timedelta(
        hours=MAX_PHOTO_AGE_HOURS
    ):
        raise ValueError(
            f"Resolution rejected: the photo is older than "
            f"{MAX_PHOTO_AGE_HOURS} hours."
        )

    # ---------------------------------------------------------
    # 4. Check that the photo was taken after the incident report.
    # ---------------------------------------------------------
    incident_created_at = _parse_datetime_utc(
        incident.get("created_at")
    )

    if incident_created_at is None:
        raise ValueError(
            "Resolution rejected: the incident reporting "
            "time is unavailable."
        )

    if captured_at < incident_created_at:
        raise ValueError(
            "Resolution rejected: the proof photo was taken "
            "before the incident was reported."
        )

    # ---------------------------------------------------------
    # 5. Require valid GPS metadata from the photo itself.
    # ---------------------------------------------------------
    photo_gps = cv.get("photo_gps")

    if not isinstance(photo_gps, dict):
        raise ValueError(
            "Resolution rejected: photo GPS metadata is missing."
        )

    try:
        photo_lat = float(photo_gps["lat"])
        photo_lon = float(photo_gps["lon"])
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError(
            "Resolution rejected: photo GPS coordinates are invalid."
        ) from None

    if not (
        -90 <= photo_lat <= 90
        and -180 <= photo_lon <= 180
    ):
        raise ValueError(
            "Resolution rejected: photo GPS coordinates "
            "are outside the valid range."
        )

    # ---------------------------------------------------------
    # 6. Validate the stored incident reference location.
    # ---------------------------------------------------------
    location = incident.get("location") or {}
    coordinates = location.get("coordinates")

    if (
        not isinstance(coordinates, (list, tuple))
        or len(coordinates) != 2
    ):
        raise ValueError(
            "Resolution rejected: the original incident "
            "location is missing."
        )

    try:
        # GeoJSON order is longitude, latitude.
        incident_lon = float(coordinates[0])
        incident_lat = float(coordinates[1])

        distance = _distance_meters(
            photo_lat,
            photo_lon,
            incident_lat,
            incident_lon,
        )

    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "Resolution rejected: incident or photo "
            "coordinates are invalid."
        ) from None

    if distance > MAX_LOCATION_DISTANCE_METERS:
        raise ValueError(
            f"Resolution rejected: the photo was taken "
            f"approximately {round(distance)} metres from "
            f"the incident. The permitted distance is "
            f"{MAX_LOCATION_DISTANCE_METERS:g} metres."
        )

    # ---------------------------------------------------------
    # 7. Return independently calculated evidence values.
    # ---------------------------------------------------------
    return {
        "captured_at": captured_at,
        "photo_gps": {
            "lat": photo_lat,
            "lon": photo_lon,
        },
        "photo_distance_m": round(distance, 1),
        "photo_age_minutes": round(
            max(
                0.0,
                photo_age.total_seconds() / 60.0,
            ),
            1,
        ),
    }


def archive_and_delete(
    mongo_db,
    incident,
    proof_url,
    how,
    cv=None,
):
    """
    Archive verified resolution evidence and remove the active incident.

    Automatic resolution requires an approved CV result.

    Admin approval may override the visual classifier's decision,
    but it cannot bypass the mandatory capture-time and GPS checks.

    The incident is archived before it is deleted from the active
    incidents collection. If deletion fails, the archive insertion
    is rolled back where possible.
    """

    cv = cv or {}

    # ---------------------------------------------------------
    # 1. Validate the CV decision for automatic resolution.
    # ---------------------------------------------------------
    if how != "admin" and cv.get("status") != "approved":
        raise ValueError(
            "Automatic resolution requires an approved CV proof."
        )

    # ---------------------------------------------------------
    # 2. Independently validate the evidence.
    # ---------------------------------------------------------
    verified = _validate_resolution_evidence(
        incident,
        cv,
    )

    if "_id" not in incident:
        raise ValueError(
            "Cannot archive the incident because its database ID "
            "is missing."
        )

    # ---------------------------------------------------------
    # 3. Prepare the archived incident document.
    # ---------------------------------------------------------
    doc = dict(incident)

    original_id = doc.pop("_id")
    doc["original_id"] = str(original_id)

    resolution_cv = {
        **cv,
        "time_verified": True,
        "location_verified": True,
        "captured_at": verified["captured_at"].isoformat(),
        "photo_gps": verified["photo_gps"],
        "photo_distance_m": verified["photo_distance_m"],
        "photo_age_minutes": verified["photo_age_minutes"],
        "capture_time_is_demo_fallback": False,
    }

    doc.update({
        "resolved_at": datetime.now(timezone.utc),
        "resolved_by": how,
        "resolution_proof_url": proof_url,
        "resolution_cv": resolution_cv,
        "resolution_time_verified": True,
        "resolution_location_verified": True,
        "resolution_photo_gps": verified["photo_gps"],
        "resolution_photo_captured_at": verified["captured_at"],
        "resolution_photo_distance_m": verified["photo_distance_m"],
        "resolution_photo_age_minutes": verified["photo_age_minutes"],
    })

    # ---------------------------------------------------------
    # 4. Insert the archive record first.
    # ---------------------------------------------------------
    archive_result = mongo_db.resolved_incidents.insert_one(doc)

    # ---------------------------------------------------------
    # 5. Delete the active record; roll back archive if deletion fails.
    # ---------------------------------------------------------
    try:
        delete_result = mongo_db.incidents.delete_one({
            "_id": original_id,
        })

        if delete_result.deleted_count != 1:
            raise RuntimeError(
                "The archived incident could not be removed from "
                "the active incidents collection."
            )

    except Exception:
        try:
            mongo_db.resolved_incidents.delete_one({
                "_id": archive_result.inserted_id,
            })
        except Exception as rollback_error:
            print(
                "CRITICAL: Could not roll back archived incident "
                f"{archive_result.inserted_id}: {rollback_error}"
            )

        raise