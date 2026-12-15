import logging
import math
import os
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

MODEL_ID = "openai/clip-vit-base-patch32"

processor = None
model = None
device = None
CV_MODEL_LOADED = False

try:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CV_MODEL_LOADED = True
except Exception as error:
    logger.warning(f"CLIP dependencies unavailable: {error}")
    CV_MODEL_LOADED = False

try:
    import imagehash  # optional: duplicate / re-used photo detection
except Exception:
    imagehash = None


# ------------------------------------------------------------------
# Tunable thresholds (test with your own photos and adjust)
# ------------------------------------------------------------------
ACCEPT_THRESHOLD = 0.50          # CLIP ranking threshold; validate on labelled data
MIN_TARGET = 0.10                # below this nothing relevant is visible -> reject
UNRELATED_REJECT = 0.50          # selfie / screenshot / indoor / pet ... -> reject
MISMATCH_REJECT = 0.60           # clearly a DIFFERENT disaster type -> reject
MAX_PHOTO_AGE_HOURS = int(os.getenv("MAX_PHOTO_AGE_HOURS", "24"))
MAX_PAST_PHOTO_DAYS = 30         # legacy-only; old photos are rejected below
DUPLICATE_HASH_DISTANCE = 5      # perceptual-hash distance = same image

PROOF_UNRELATED_REJECT = 0.45
PROOF_ROAD_CLOSED_REJECT = 0.45
PROOF_HAZARD_STILL = 0.60        # total hazard probability -> still active
PROOF_HAZARD_GONE = 0.35         # at or below -> hazard cleared
PROOF_SCENE_OK = 0.80            # image-to-image similarity: same place
PROOF_SCENE_BAD = 0.60           # below this: different place -> reject

# Strict image metadata requirements for report photos and resolution proofs.
# A photo must have EXIF capture time + EXIF GPS; no metadata means rejection.
MAX_LOCATION_DISTANCE_METERS = float(os.getenv("MAX_LOCATION_DISTANCE_METERS", "500"))
CLOCK_SKEW_MINUTES = int(os.getenv("PHOTO_CLOCK_SKEW_MINUTES", "5"))
PHOTO_EXIF_TIMEZONE = os.getenv("PHOTO_EXIF_TIMEZONE", "Asia/Kolkata")
REJECT_OLD_PHOTOS = True

# DEMO ONLY. When enabled, the browser's File.lastModified timestamp may be
# used as a freshness estimate if EXIF capture time is missing. This is NOT
# the true photo capture time and never qualifies an image for auto-approval.
# Missing GPS is routed to admin review in this mode, not accepted as verified.
DEMO_USE_FILE_LAST_MODIFIED = (
    os.getenv("DEMO_USE_FILE_LAST_MODIFIED", "false").strip().lower()
    in {"1", "true", "yes", "on"}
)

# ------------------------------------------------------------------
# Prompt groups. Several prompts per group are averaged (ensembling)
# so every group has equal weight in the softmax.
# ------------------------------------------------------------------
HAZARD_PROMPTS = {
    "Flood": [
        "a photo of a flooded street with water covering the road",
        "a photo of floodwater entering houses",
        "a photo of waterlogging or a river overflowing",
    ],
    "Blocked Road": [
        "a photo of a road blocked by debris, rocks or fallen objects",
        "a photo of a road obstructed by vehicles or barricades",
        "a photo of an impassable blocked road",
    ],
    "Structural Damage": [
        "a photo of a collapsed building with rubble",
        "a photo of a building with cracked or fallen walls",
        "a photo of a badly damaged structure or bridge",
    ],
    "Landslide": [
        "a photo of a landslide with mud and rocks on a road",
        "a photo of a hillside collapse with debris",
        "a photo of soil and boulders that slid down a slope",
    ],
    "Fire": [
        "a photo of a building on fire with flames and smoke",
        "a photo of a wildfire burning",
        "a photo of heavy black smoke and flames",
    ],
    "Fallen Tree": [
        "a photo of a fallen tree lying across a road",
        "a photo of a large tree uprooted and blocking the path",
        "a photo of a tree that fell on a house or car",
    ],
}

# Things that must never be accepted as incident / proof photos.
IRRELEVANT_PROMPTS = {
    "selfie_or_portrait": [
        "a selfie of a person",
        "a portrait photo of a person's face",
        "a profile picture of a person",
    ],
    "screenshot_or_text": [
        "a screenshot of a phone screen",
        "a photo of a document with text",
        "a poster or banner with text",
    ],
    "indoor": [
        "a photo of a living room",
        "a photo inside a house or office",
        "a photo of a bedroom or kitchen",
    ],
    "food_or_object": [
        "a photo of food on a plate",
        "a close-up of an everyday object on a table",
        "a photo of a product",
    ],
    "animal": [
        "a photo of a pet dog",
        "a photo of a cat",
        "a photo of an animal",
    ],
    "cartoon_or_meme": [
        "a cartoon or illustration",
        "a meme image",
        "a logo or icon",
    ],
}

# A clean scene: BAD for a new report, GOOD for a resolution proof.
CLEAN_SCENE_PROMPTS = {
    "normal_scene": [
        "a photo of a normal clean street with no damage",
        "a photo of a calm dry open road",
        "a photo of a normal undamaged area",
    ],
}

ROAD_CLOSED_PROMPTS = {
    "road_closed": [
        "a road closed sign or detour sign",
        "traffic barricades blocking a street",
        "a closed road with construction barriers",
    ],
}

ALL_PROMPTS = {
    **HAZARD_PROMPTS,
    **IRRELEVANT_PROMPTS,
    **CLEAN_SCENE_PROMPTS,
    **ROAD_CLOSED_PROMPTS,
}

LABELS = {
    "selfie_or_portrait": "Selfie / portrait",
    "screenshot_or_text": "Screenshot or text image",
    "indoor": "Indoor photo",
    "food_or_object": "Everyday object",
    "animal": "Animal photo",
    "cartoon_or_meme": "Cartoon / meme",
    "normal_scene": "Normal scene, no incident",
    "road_closed": "Road closed / barricade",
}
IRRELEVANT_TEXT = {
    "selfie_or_portrait": "a selfie or portrait",
    "screenshot_or_text": "a screenshot or text image",
    "indoor": "an indoor photo",
    "food_or_object": "an everyday object",
    "animal": "an animal photo",
    "cartoon_or_meme": "a cartoon or meme",
}

_group_cache = {}


# ------------------------------------------------------------------
# Model helpers
# ------------------------------------------------------------------
def get_model():
    global processor, model

    if not CV_MODEL_LOADED:
        return None, None

    if processor is None or model is None:
        processor = CLIPProcessor.from_pretrained(MODEL_ID)
        model = CLIPModel.from_pretrained(MODEL_ID)
        model.to(device)
        model.eval()

    return processor, model


def _tensor(x):
    if torch.is_tensor(x):
        return x
    return getattr(x, "pooler_output", x[0])


def _embed_text(prompts):
    image_processor, clip_model = get_model()
    inputs = image_processor(text=prompts, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        emb = _tensor(clip_model.get_text_features(**inputs))
    emb = emb / emb.norm(dim=-1, keepdim=True)
    mean = emb.mean(dim=0)
    return mean / mean.norm()


def _embed_image(image):
    image_processor, clip_model = get_model()
    inputs = image_processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        emb = _tensor(clip_model.get_image_features(**inputs))[0]
    return emb / emb.norm()


def _group_vectors(custom_text=None):
    for name, prompts in ALL_PROMPTS.items():
        if name not in _group_cache:
            _group_cache[name] = _embed_text(prompts)
    vectors = dict(_group_cache)
    if custom_text:
        vectors["Custom"] = _embed_text([
            f"a photo of {custom_text}",
            f"a photo showing {custom_text}",
            f"an emergency scene of {custom_text}",
        ])
    return vectors


def _classify(image_vec, vectors, exclude=()):
    names = [n for n in vectors if n not in exclude]
    matrix = torch.stack([vectors[n] for n in names])
    probs = (100.0 * (matrix @ image_vec)).softmax(dim=0).cpu().tolist()
    return dict(zip(names, probs))


def _detections(probs, top=5):
    items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:top]
    return [
        {"label": LABELS.get(name, name), "confidence": round(p * 100, 2)}
        for name, p in items
    ]


# ------------------------------------------------------------------
# Image helpers
# ------------------------------------------------------------------
def get_image_details(image_path):
    if not image_path or not os.path.exists(image_path):
        return False, None, None, None

    try:
        with Image.open(image_path) as image:
            image.verify()

        with Image.open(image_path) as image:
            return True, image.size[0], image.size[1], image.format

    except UnidentifiedImageError:
        return False, None, None, None

    except Exception as error:
        logger.error(f"Image validation error: {error}")
        return False, None, None, None


def _as_utc(value):
    """Return an aware UTC datetime; legacy naive Mongo timestamps are UTC."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _capture_time(exif):
    """Read EXIF capture time as UTC. No-offset times use PHOTO_EXIF_TIMEZONE."""
    try:
        exif_ifd = {}
        try:
            exif_ifd = exif.get_ifd(0x8769)
        except Exception:
            pass
        raw = (
            exif_ifd.get(36867) or exif_ifd.get(36868)
            or exif.get(36867) or exif.get(306)
        )
        if not raw:
            return None
        taken = datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S")
        offset = exif_ifd.get(0x9011)
        match = re.fullmatch(r"([+-])(\d{2}):(\d{2})", str(offset or "").strip())
        if match:
            delta = timedelta(hours=int(match.group(2)), minutes=int(match.group(3)))
            if match.group(1) == "-":
                delta = -delta
            return taken.replace(tzinfo=timezone(delta)).astimezone(timezone.utc)
        try:
            zone = ZoneInfo(PHOTO_EXIF_TIMEZONE)
        except Exception:
            logger.warning("Invalid PHOTO_EXIF_TIMEZONE=%r; using UTC", PHOTO_EXIF_TIMEZONE)
            zone = timezone.utc
        return taken.replace(tzinfo=zone).astimezone(timezone.utc)
    except Exception as error:
        logger.debug("Could not read EXIF capture time: %s", error)
        return None


def _dms_to_deg(dms, ref):
    degrees = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
    if str(ref).strip().upper() in ("S", "W"):
        degrees = -degrees
    return degrees


def _capture_gps(exif):
    """Return EXIF GPS as (latitude, longitude), or None."""
    try:
        gps = exif.get_ifd(0x8825)
        if not gps:
            return None
        lat = _dms_to_deg(gps[2], gps[1])
        lon = _dms_to_deg(gps[4], gps[3])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None
        if lat == 0.0 and lon == 0.0:
            return None
        return lat, lon
    except Exception:
        return None


def _load_rgb(image_path, demo_file_last_modified_ms=None):
    """Return RGB image, timestamp, GPS, and timestamp source.

    EXIF capture time is always preferred. In demo mode only, the browser's
    File.lastModified timestamp is used as a freshness estimate when EXIF time
    is absent. It is explicitly marked as unverified and cannot auto-approve.
    """
    with Image.open(image_path) as source:
        exif = source.getexif()
        taken = _capture_time(exif)
        gps = _capture_gps(exif)
        image = ImageOps.exif_transpose(source).convert("RGB")

    timestamp_source = "exif" if taken is not None else None
    if taken is None and DEMO_USE_FILE_LAST_MODIFIED:
        try:
            timestamp_ms = float(demo_file_last_modified_ms)
            if timestamp_ms > 0:
                taken = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
                timestamp_source = "browser_file_last_modified_demo"
        except (TypeError, ValueError, OSError, OverflowError):
            # No valid browser timestamp; normal strict missing-time rejection applies.
            pass

    return image, taken, gps, timestamp_source


def distance_meters(lat1, lon1, lat2, lon2):
    """Haversine distance in metres."""
    if any(value is None for value in (lat1, lon1, lat2, lon2)):
        raise ValueError("All coordinates are required to calculate distance.")
    lat1, lon1, lat2, lon2 = map(float, (lat1, lon1, lat2, lon2))
    if not (-90 <= lat1 <= 90 and -90 <= lat2 <= 90
            and -180 <= lon1 <= 180 and -180 <= lon2 <= 180):
        raise ValueError("Coordinates are outside valid latitude/longitude ranges.")
    earth_radius = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2)
    a = min(1.0, max(0.0, a))
    return earth_radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _check_metadata(
    taken,
    gps,
    ref_lat,
    ref_lon,
    not_before=None,
    time_source="exif",
):
    """Validate freshness and EXIF GPS.

    In demo mode, a browser file timestamp may be used to reject obviously
    old files, but it is never treated as a verified capture timestamp.
    When demo mode is enabled, missing GPS is sent to review instead of being
    treated as verified. Outside demo mode, missing EXIF time/GPS is rejected.
    """
    now = datetime.now(timezone.utc)
    taken_utc = _as_utc(taken)
    created_utc = _as_utc(not_before)
    is_demo_timestamp = time_source == "browser_file_last_modified_demo"
    info = {
        "time_verified": False,
        "location_verified": False,
        "captured_at": taken_utc.isoformat() if taken_utc else None,
        "photo_gps": {"lat": float(gps[0]), "lon": float(gps[1])} if gps else None,
        "photo_distance_m": None,
        "photo_age_minutes": None,
        "max_photo_age_hours": MAX_PHOTO_AGE_HOURS,
        "max_location_distance_meters": MAX_LOCATION_DISTANCE_METERS,
        "capture_time_source": time_source,
        "capture_time_is_demo_fallback": is_demo_timestamp,
    }

    def reject(reason, message):
        return {"verdict": "reject", "reason": reason, "message": message, "info": info}

    def unverified(reason, message):
        return {"verdict": "unverified", "reason": reason, "message": message, "info": info}

    if taken_utc is None:
        return reject(
            "missing_capture_time",
            "Photo rejected: no EXIF capture time was found and no valid demo file timestamp was supplied.",
        )

    if taken_utc > now + timedelta(minutes=CLOCK_SKEW_MINUTES):
        return reject(
            "photo_time_in_future",
            "Photo rejected: the timestamp is in the future. Check the camera or computer date.",
        )

    age = now - taken_utc
    info["photo_age_minutes"] = round(max(0.0, age.total_seconds() / 60.0), 1)
    if REJECT_OLD_PHOTOS and age > timedelta(hours=MAX_PHOTO_AGE_HOURS):
        return reject(
            "photo_too_old",
            f"Photo rejected: its timestamp is older than {MAX_PHOTO_AGE_HOURS} hours. Upload a newer image for this demo.",
        )

    # Browser last-modified is not the capture time, so never use it to prove
    # that a resolution photo was taken after the incident was reported.
    if created_utc and not is_demo_timestamp and taken_utc < created_utc:
        return reject(
            "proof_before_report",
            "Photo rejected: it was captured before this incident was reported.",
        )

    info["time_verified"] = not is_demo_timestamp

    if gps is None:
        message = (
            "Demo mode: the file timestamp was used only as a freshness estimate; "
            "EXIF GPS is missing. This image is unverified and sent to admin review."
            if DEMO_USE_FILE_LAST_MODIFIED
            else "Photo rejected: no EXIF GPS coordinates were found. Enable camera location tagging and upload the original photo."
        )
        if DEMO_USE_FILE_LAST_MODIFIED:
            return unverified("missing_gps_location", message)
        return reject("missing_gps_location", message)

    if ref_lat is None or ref_lon is None:
        return reject(
            "reference_location_missing",
            "Photo rejected: the incident reference location is missing, so the photo location cannot be verified.",
        )

    try:
        ref_lat, ref_lon = float(ref_lat), float(ref_lon)
        if not (-90 <= ref_lat <= 90 and -180 <= ref_lon <= 180):
            raise ValueError("Invalid reference coordinates")
        dist = distance_meters(gps[0], gps[1], ref_lat, ref_lon)
    except (TypeError, ValueError) as error:
        logger.warning("Invalid photo/reference GPS coordinates: %s", error)
        return reject(
            "invalid_location_coordinates",
            "Photo rejected: valid photo GPS and incident coordinates are required.",
        )

    info["photo_distance_m"] = round(dist, 1)
    if dist > MAX_LOCATION_DISTANCE_METERS:
        return reject(
            "location_mismatch",
            f"Photo rejected: its GPS is {round(dist)} m from the incident location; the limit is {round(MAX_LOCATION_DISTANCE_METERS)} m.",
        )
    info["location_verified"] = True

    if is_demo_timestamp:
        return unverified(
            "demo_timestamp_fallback",
            "Demo file timestamp used only as a freshness estimate. Capture time is unverified; sent to admin review.",
        )

    return {"verdict": "ok", "reason": None, "message": None, "info": info}


def _target_key(incident_type, custom_text):
    """Returns (probability key, custom text). key None = any hazard counts."""
    if incident_type in HAZARD_PROMPTS:
        return incident_type, None
    text = (custom_text or "").strip()
    if incident_type and incident_type != "Other" and not text:
        text = re.sub(r"[^A-Za-z0-9 ]", " ", incident_type).strip()
    if text:
        return "Custom", text
    return None, None


def _hazard_total(probs):
    return sum(p for n, p in probs.items() if n in HAZARD_PROMPTS or n == "Custom")


def _target_prob(probs, key):
    return probs[key] if key else _hazard_total(probs)


def _irrelevant_total(probs):
    return sum(probs.get(n, 0.0) for n in IRRELEVANT_PROMPTS)


def _top_of(probs, names):
    names = [n for n in names if n in probs]
    return max(names, key=lambda n: probs[n])


# ------------------------------------------------------------------
# 1. New incident report
# ------------------------------------------------------------------
def verify_incident_image(image_path, incident_type=None, custom_type=None,
                          known_hashes=None, reported_lat=None,
                          reported_lon=None, demo_file_last_modified_ms=None):
    """
    Screen a newly submitted incident image against the SELECTED type.

    Order: valid image -> required EXIF capture time/GPS and age/location checks -> CLIP content checks.

    status: approved | pending_review (admin) | rejected | invalid_image
    known_hashes: iterable of (incident_id, phash_hex) already in the DB.
    reported_lat/lon: location the user submitted the report from.
    """
    is_valid, width, height, image_format = get_image_details(image_path)
    meta = {
        "image_width": width,
        "image_height": height,
        "image_format": image_format,
        "model": "CLIP Zero-Shot Image Classifier",
        "incident_type": incident_type,
    }

    if not is_valid:
        return {
            **meta,
            "status": "invalid_image",
            "reason": "invalid_image",
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
            "message": "The uploaded file is not a valid image.",
        }

    # ---- STEP 1: photo time + location (needs no CLIP model) ----
    try:
        image, taken, gps, time_source = _load_rgb(
            image_path,
            demo_file_last_modified_ms=demo_file_last_modified_ms,
        )
    except Exception as error:
        logger.error(f"Incident image load error: {error}")
        return {
            **meta,
            "status": "invalid_image",
            "reason": "invalid_image",
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
            "message": "The uploaded file could not be read as an image.",
        }

    md = _check_metadata(
        taken,
        gps,
        reported_lat,
        reported_lon,
        time_source=time_source,
    )
    md_info = md["info"]
    base = {
        **meta,
        **md_info,
        "captured_at": taken.isoformat() if taken else None,
        "has_capture_time": taken is not None,
        "has_gps": gps is not None,
        "capture_time_source": time_source,
        "capture_time_is_demo_fallback": (
            time_source == "browser_file_last_modified_demo"
        ),
    }

    if md["verdict"] == "reject":
        return {
            **base,
            "status": "rejected",
            "reason": md["reason"],
            "message": md["message"],
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
        }

    if not CV_MODEL_LOADED:
        return {
            **base,
            "status": "pending_review",
            "reason": "cv_unavailable",
            "confidence_score": 0.0,
            "detected_labels": ["Image received"],
            "detections": [],
            "message": "Image is valid but CV is unavailable - sent to admin.",
        }

    try:
        key, custom = _target_key(incident_type, custom_type)
        probs = _classify(
            _embed_image(image),
            _group_vectors(custom),
            exclude=("road_closed",),
        )

        target = _target_prob(probs, key)
        irrelevant = _irrelevant_total(probs) + probs.get("normal_scene", 0.0)
        top_irrelevant = _top_of(probs, list(IRRELEVANT_PROMPTS))
        other_hazards = [h for h in HAZARD_PROMPTS if h != key]
        top_other = _top_of(probs, other_hazards)
        shown_type = custom or incident_type or "incident"

        # Extra diagnostic flag; stale photos have already been rejected by the metadata gate.
        is_past, photo_note, age = False, None, None
        if taken:
            age = datetime.now(timezone.utc) - _as_utc(taken)
            if age > timedelta(hours=MAX_PHOTO_AGE_HOURS):
                is_past = True
                photo_note = f"Past photo - captured on {taken:%d %b %Y, %H:%M}"

        phash, duplicate_of = None, None
        if imagehash is not None:
            ph = imagehash.phash(image)
            phash = str(ph)
            for incident_id, hex_hash in known_hashes or []:
                try:
                    if ph - imagehash.hex_to_hash(hex_hash) <= DUPLICATE_HASH_DISTANCE:
                        duplicate_of = incident_id
                        break
                except Exception:
                    continue

        result = {
            **base,
            "confidence_score": round(target, 4),
            "detected_labels": [_detections(probs, 1)[0]["label"]],
            "detections": _detections(probs),
            "is_past_photo": is_past,
            "photo_note": photo_note,
            "phash": phash,
            "duplicate_of": duplicate_of,
        }

        if irrelevant >= UNRELATED_REJECT:
            what = IRRELEVANT_TEXT.get(top_irrelevant, "a normal scene with no incident")
            if probs.get("normal_scene", 0.0) > probs[top_irrelevant]:
                what = "a normal scene with no incident"
            return {
                **result,
                "status": "rejected",
                "reason": "unrelated_image",
                "message": (
                    f"Report rejected: this looks like {what}, not a photo of "
                    f"{shown_type}. Upload a clear photo of the incident."
                ),
            }

        if probs[top_other] >= MISMATCH_REJECT and target < 0.20:
            return {
                **result,
                "status": "rejected",
                "reason": "type_mismatch",
                "message": (
                    f"Report rejected: the photo looks like {top_other}, which "
                    f"does not match the selected type ({shown_type})."
                ),
            }

        if target < MIN_TARGET:
            return {
                **result,
                "status": "rejected",
                "reason": "no_incident_visible",
                "message": f"Report rejected: no visible evidence of {shown_type}.",
            }

        if duplicate_of:
            return {
                **result,
                "status": "pending_review",
                "reason": "duplicate_image",
                "message": "This image was already used in another report - sent to admin.",
            }

        if age and age > timedelta(days=MAX_PAST_PHOTO_DAYS):
            return {
                **result,
                "status": "pending_review",
                "reason": "very_old_photo",
                "message": "Photo is very old - sent to admin for review.",
            }

        # NEW: content looks right, but time/GPS could not be verified
        if md["verdict"] == "unverified":
            return {
                **result,
                "status": "pending_review",
                "reason": md["reason"],
                "message": md["message"],
            }

        if target >= ACCEPT_THRESHOLD:
            return {
                **result,
                "status": "approved",
                "reason": "matches_incident",
                "message": (
                    f"Photo matches {shown_type} "
                    f"({round(target * 100, 1)}% confidence), taken at the "
                    f"reported location and time."
                ),
            }

        return {
            **result,
            "status": "pending_review",
            "reason": "low_confidence",
            "message": "Low confidence - sent to admin for manual review.",
        }

    except Exception as error:
        logger.error(f"Incident CV error: {error}")
        return {
            **base,
            "status": "pending_review",
            "reason": "cv_error",
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
            "message": "CV could not analyse this image - sent to admin.",
        }


# ------------------------------------------------------------------
# 2. Resolution proof
# ------------------------------------------------------------------
def verify_resolution_proof(image_path, incident_type, custom_type=None,
                            original_image_path=None, incident_created_at=None,
                            incident_lat=None, incident_lon=None,
                            submitter_lat=None, submitter_lon=None,
                            demo_file_last_modified_ms=None):
    """
    Verify the proof photo for an active incident.

    Order: valid image -> required EXIF time/GPS checks -> CLIP content checks.
    The submitter's live browser location is not collected or required.

    status: approved (delete incident) | pending_review (admin) | rejected | invalid_image

    Approved ONLY when ALL hold: photo time and GPS are verified, it is fresh,
    taken after the report, taken at the incident location, not the reported
    photo, it shows the SAME place, the hazard is gone, no road closure, not
    unrelated. Anything unsure goes to the admin instead of being auto-approved.
    """
    is_valid, width, height, image_format = get_image_details(image_path)
    meta = {
        "image_width": width,
        "image_height": height,
        "image_format": image_format,
        "model": "CLIP Resolution Proof Verifier",
        "incident_type": incident_type,
        "mode": "Strict_Resolution_Proof_Check",
    }

    if not is_valid:
        return {
            **meta,
            "status": "invalid_image",
            "reason": "invalid_image",
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
            "message": "The uploaded proof is not a valid image.",
        }

    # Require the incident's stored reference location, but do not request or
    # collect the submitter's live browser location.
    if None in (incident_lat, incident_lon):
        return {
            **meta,
            "status": "rejected",
            "reason": "incident_location_unavailable",
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
            "time_verified": False,
            "location_verified": False,
            "message": (
                "Proof rejected: the incident has no valid reference coordinates, "
                "so the photo location cannot be checked."
            ),
        }

    # ---- Photo time + EXIF GPS (no live submitter location) ----
    try:
        proof, taken, gps, time_source = _load_rgb(
            image_path,
            demo_file_last_modified_ms=demo_file_last_modified_ms,
        )
    except Exception as error:
        logger.error(f"Proof image load error: {error}")
        return {
            **meta,
            "status": "invalid_image",
            "reason": "invalid_image",
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
            "message": "The uploaded proof could not be read as an image.",
        }

    md = _check_metadata(
        taken,
        gps,
        incident_lat,
        incident_lon,
        not_before=incident_created_at,
        time_source=time_source,
    )
    base = {
        **meta,
        **md["info"],
        "captured_at": taken.isoformat() if taken else None,
        "has_capture_time": taken is not None,
        "has_gps": gps is not None,
        "capture_time_source": time_source,
        "capture_time_is_demo_fallback": (
            time_source == "browser_file_last_modified_demo"
        ),
    }

    if md["verdict"] == "reject":
        return {
            **base,
            "status": "rejected",
            "reason": md["reason"],
            "message": md["message"],
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
        }

    if not CV_MODEL_LOADED:
        return {
            **base,
            "status": "pending_review",
            "reason": "cv_unavailable",
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
            "message": "Computer vision is unavailable - sent to admin.",
        }

    try:
        key, custom = _target_key(incident_type, custom_type)
        proof_vec = _embed_image(proof)
        probs = _classify(proof_vec, _group_vectors(custom))

        hazard = _hazard_total(probs)
        unrelated = _irrelevant_total(probs)
        road_closed = probs.get("road_closed", 0.0)
        top_irrelevant = _top_of(probs, list(IRRELEVANT_PROMPTS))
        shown_type = custom or incident_type or "incident"

        similarity = None
        reused = False
        if original_image_path and os.path.exists(original_image_path):
            original, _, _, _ = _load_rgb(original_image_path)
            similarity = float(proof_vec @ _embed_image(original))
            if imagehash is not None:
                reused = (
                    imagehash.phash(proof) - imagehash.phash(original)
                    <= DUPLICATE_HASH_DISTANCE
                )

        result = {
            **base,
            "confidence_score": round(1 - hazard, 4),
            "detected_labels": [_detections(probs, 1)[0]["label"]],
            "detections": _detections(probs),
            "hazard_score": round(hazard, 4),
            "scene_similarity": None if similarity is None else round(similarity, 4),
        }

        def reject(reason, message):
            return {**result, "status": "rejected", "reason": reason, "message": message}

        if reused:
            return reject("same_photo_reused",
                          "Proof rejected: this is the same photo that was reported. "
                          "Upload a new photo taken now.")

        if unrelated >= PROOF_UNRELATED_REJECT:
            what = IRRELEVANT_TEXT.get(top_irrelevant, "an unrelated image")
            return reject("unrelated_image",
                          f"Proof rejected: this looks like {what}, not the "
                          "incident location.")

        if road_closed >= PROOF_ROAD_CLOSED_REJECT:
            return reject("road_still_closed",
                          "Proof rejected: the road still appears closed or blocked. "
                          "Upload an image showing the area open and safe.")

        if hazard >= PROOF_HAZARD_STILL:
            return reject("hazard_still_active",
                          f"Proof rejected: the {shown_type} hazard may still be "
                          "active in this photo.")

        if similarity is not None and similarity < PROOF_SCENE_BAD:
            return reject("different_location",
                          "Proof rejected: this photo does not match the reported "
                          "location.")

        # NEW: never auto-resolve without verified photo time + GPS
        if md["verdict"] == "unverified":
            return {
                **result,
                "status": "pending_review",
                "reason": md["reason"],
                "message": md["message"],
            }

        if (
            similarity is not None
            and similarity >= PROOF_SCENE_OK
            and hazard <= PROOF_HAZARD_GONE
            and unrelated < 0.25
            and road_closed < 0.25
        ):
            return {
                **result,
                "status": "approved",
                "reason": "clear_scene_verified",
                "message": (
                    f"Proof accepted: fresh photo taken at the incident "
                    f"location, {shown_type} hazard cleared "
                    f"({round(similarity * 100, 1)}% scene match)."
                ),
            }

        return {
            **result,
            "status": "pending_review",
            "reason": "uncertain_scene",
            "message": "Not confident enough to verify - sent to admin for review.",
        }

    except Exception as error:
        logger.error(f"Proof CV verification error: {error}")
        return {
            **base,
            "status": "pending_review",
            "reason": "cv_error",
            "confidence_score": 0.0,
            "detected_labels": [],
            "detections": [],
            "message": "CV could not verify this proof - sent to admin.",
        }