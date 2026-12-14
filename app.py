import os
import uuid
import logging
import threading
import time
from io import BytesIO
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import requests

from PIL import Image, ImageOps, UnidentifiedImageError
from flask import (
    Flask,
    jsonify,
    request,
    render_template,
    send_file,
    url_for
)

# ==========================================================
# FLASK CONFIGURATION
# ==========================================================

cv2.setNumThreads(1)

BASE_DIR = Path(__file__).resolve().parent
GENERATED_DIR = BASE_DIR / "static" / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

MAX_FILE_SIZE = 5 * 1024 * 1024
MAX_IMAGE_DIMENSION = 2048

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

VALID_CATEGORIES = {
    "necklace",
    "earrings",
    "maang_tikka"
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("jewellery_try_on")

face_mesh = None
face_mesh_lock = threading.RLock()


# ==========================================================
# IMAGE UPLOAD HELPERS
# ==========================================================

def api_error(message, status=400):
    return jsonify({
        "success": False,
        "error": message,
        "message": message
    }), status


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def load_uploaded_image(upload, preserve_alpha=False):

    if upload is None or not upload.filename:
        raise ValueError("Please upload both photographs.")

    if not allowed_file(upload.filename):
        raise ValueError(
            "Only JPG, JPEG, PNG and WEBP images are supported."
        )

    raw = upload.read(MAX_FILE_SIZE + 1)

    if not raw:
        raise ValueError("The uploaded image is empty.")

    if len(raw) > MAX_FILE_SIZE:
        raise ValueError("Each image must be 5 MB or smaller.")

    try:
        image = Image.open(BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        image.load()

        image = image.convert(
            "RGBA" if preserve_alpha else "RGB"
        )

        image.thumbnail(
            (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION),
            Image.Resampling.LANCZOS
        )

        return image

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):
        raise ValueError(
            "The uploaded file is not a valid supported image."
        )


# ==========================================================
# MEDIAPIPE FACE LANDMARKS
# ==========================================================

def get_face_mesh():

    global face_mesh

    if face_mesh is None:

        with face_mesh_lock:

            if face_mesh is None:

                logger.info(
                    "Initializing MediaPipe Face Mesh..."
                )

                face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5
                )

                logger.info(
                    "MediaPipe Face Mesh initialized."
                )

    return face_mesh


def get_face_landmarks(person_image):

    rgb = np.asarray(
        person_image.convert("RGB")
    )

    with face_mesh_lock:
        results = get_face_mesh().process(rgb)

    if not results.multi_face_landmarks:
        raise ValueError(
            "No face detected. Upload a clear, front-facing photo."
        )

    h, w = rgb.shape[:2]

    face = results.multi_face_landmarks[0].landmark

    indices = (
        10,
        152,
        234,
        454,
        127,
        356,
        168,
        6
    )

    points = {}

    for idx in indices:

        p = face[idx]

        points[idx] = (
            max(0, min(w - 1, int(p.x * w))),
            max(0, min(h - 1, int(p.y * h)))
        )

    return points


# ==========================================================
# BACKGROUND REMOVAL
# ==========================================================

def _alpha_bbox(image):

    alpha = image.getchannel("A")
    bbox = alpha.getbbox()

    if bbox is None:
        raise ValueError(
            "No visible jewellery found in the uploaded image."
        )

    return bbox


def remove_background_opencv(image):

    image = image.convert("RGBA")

    alpha = image.getchannel("A")

    if alpha.getextrema()[0] < 255:
        return image.crop(_alpha_bbox(image))

    rgb = np.asarray(
        image.convert("RGB")
    )

    bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    h, w = bgr.shape[:2]

    if w < 30 or h < 30:
        raise ValueError(
            "The jewellery image is too small."
        )

    margin_x = max(1, int(w * 0.03))
    margin_y = max(1, int(h * 0.03))

    rect = (
        margin_x,
        margin_y,
        max(1, w - 2 * margin_x),
        max(1, h - 2 * margin_y)
    )

    mask = np.zeros((h, w), np.uint8)

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    try:

        cv2.grabCut(
            bgr,
            mask,
            rect,
            bg_model,
            fg_model,
            2,
            cv2.GC_INIT_WITH_RECT
        )

    except cv2.error:

        logger.exception("GrabCut failed")

        raise ValueError(
            "Could not separate jewellery from its background. "
            "Try a clear product photo or a transparent PNG."
        )

    foreground = np.where(
        (mask == cv2.GC_FGD)
        | (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    foreground = cv2.GaussianBlur(
        foreground,
        (3, 3),
        0
    )

    rgba = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2RGBA
    )

    rgba[:, :, 3] = foreground

    result = Image.fromarray(
        rgba,
        "RGBA"
    )

    return result.crop(_alpha_bbox(result))


def trim_transparent(image, padding=2):

    image = image.convert("RGBA")

    bbox = image.getchannel("A").getbbox()

    if bbox is None:
        raise ValueError(
            "No visible jewellery was detected."
        )

    l, t, r, b = bbox

    l = max(0, l - padding)
    t = max(0, t - padding)

    r = min(image.width, r + padding)
    b = min(image.height, b + padding)

    return image.crop((l, t, r, b))


# ==========================================================
# JEWELLERY OVERLAY HELPERS
# ==========================================================

def overlay_image(background, overlay, position):

    background = background.convert("RGBA")
    overlay = overlay.convert("RGBA")

    x, y = map(int, position)

    left = max(0, x)
    top = max(0, y)

    right = min(
        background.width,
        x + overlay.width
    )

    bottom = min(
        background.height,
        y + overlay.height
    )

    if left >= right or top >= bottom:
        return background

    clipped = overlay.crop((
        left - x,
        top - y,
        right - x,
        bottom - y
    ))

    background.alpha_composite(
        clipped,
        (left, top)
    )

    return background


def resize_jewellery(
    jewellery,
    target_width,
    max_height=None
):

    target_width = max(
        1,
        min(int(target_width), MAX_IMAGE_DIMENSION)
    )

    scale = target_width / max(
        1,
        jewellery.width
    )

    target_height = max(
        1,
        int(jewellery.height * scale)
    )

    if max_height and target_height > max_height:

        scale = max_height / max(
            1,
            jewellery.height
        )

        target_width = max(
            1,
            int(jewellery.width * scale)
        )

        target_height = max(
            1,
            int(jewellery.height * scale)
        )

    return jewellery.resize(
        (target_width, target_height),
        Image.Resampling.LANCZOS
    )


def _main_components(
    image,
    min_area_ratio=0.002
):

    alpha = np.asarray(
        image.getchannel("A")
    )

    binary = (
        alpha > 70
    ).astype(np.uint8)

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary,
            8
        )
    )

    min_area = max(
        20,
        int(
            binary.shape[0]
            * binary.shape[1]
            * min_area_ratio
        )
    )

    components = []

    for label in range(1, count):

        x, y, w, h, area = stats[label]

        if area >= min_area:

            crop = image.crop((
                x,
                y,
                x + w,
                y + h
            ))

            components.append((
                area,
                x,
                y,
                crop
            ))

    components.sort(
        key=lambda item: item[1]
    )

    return components


# ==========================================================
# EARRINGS
# ==========================================================

def separate_earring_pair(jewellery):

    jewellery = trim_transparent(jewellery)

    components = _main_components(jewellery)

    if len(components) >= 2:

        largest = sorted(
            components,
            key=lambda item: item[0],
            reverse=True
        )[:2]

        largest.sort(
            key=lambda item: item[1]
        )

        area_ratio = (
            min(largest[0][0], largest[1][0])
            / max(largest[0][0], largest[1][0])
        )

        x_gap = (
            largest[1][1]
            - (
                largest[0][1]
                + largest[0][3].width
            )
        )

        if area_ratio >= 0.28 and x_gap >= -3:

            return (
                trim_transparent(largest[0][3]),
                trim_transparent(largest[1][3]),
                True
            )

    if jewellery.width >= jewellery.height * 1.35:

        mid = jewellery.width // 2

        left = trim_transparent(
            jewellery.crop((
                0,
                0,
                mid,
                jewellery.height
            ))
        )

        right = trim_transparent(
            jewellery.crop((
                mid,
                0,
                jewellery.width,
                jewellery.height
            ))
        )

        if left.width > 3 and right.width > 3:
            return left, right, True

    return (
        jewellery,
        jewellery.transpose(
            Image.Transpose.FLIP_LEFT_RIGHT
        ),
        False
    )


def apply_earrings(person, jewellery, points):

    left_face = points[234]
    right_face = points[454]

    forehead = points[10]
    chin = points[152]

    face_width = abs(
        right_face[0] - left_face[0]
    )

    face_height = abs(
        chin[1] - forehead[1]
    )

    first, second, is_pair = (
        separate_earring_pair(jewellery)
    )

    target_width = max(
        16,
        int(face_width * 0.20)
    )

    first = resize_jewellery(
        first,
        target_width,
        max_height=int(face_height * 0.32)
    )

    second = resize_jewellery(
        second,
        target_width,
        max_height=int(face_height * 0.32)
    )

    ear_y = int(
        (left_face[1] + right_face[1]) / 2
        + face_height * 0.04
    )

    left_x = (
        left_face[0]
        - int(first.width * 0.78)
    )

    right_x = (
        right_face[0]
        - int(second.width * 0.22)
    )

    person = overlay_image(
        person,
        first,
        (left_x, ear_y)
    )

    person = overlay_image(
        person,
        second,
        (right_x, ear_y)
    )

    logger.info(
        "Earrings processed; uploaded_pair_detected=%s",
        is_pair
    )

    return person


# ==========================================================
# NECKLACE
# ==========================================================

def apply_necklace(person, jewellery, points):

    left = points[234]
    right = points[454]

    chin = points[152]
    forehead = points[10]

    face_width = abs(
        right[0] - left[0]
    )

    face_height = abs(
        chin[1] - forehead[1]
    )

    center_x = (
        left[0] + right[0]
    ) // 2

    target_width = int(
        face_width * 1.38
    )

    piece = resize_jewellery(
        trim_transparent(jewellery),
        target_width,
        max_height=int(face_height * 0.72)
    )

    top_y = (
        chin[1]
        + int(face_height * 0.07)
    )

    return overlay_image(
        person,
        piece,
        (
            center_x - piece.width // 2,
            top_y
        )
    )


# ==========================================================
# MAANG TIKKA
# ==========================================================

def apply_maang_tikka(person, jewellery, points):

    left = points[234]
    right = points[454]

    forehead = points[10]
    chin = points[152]

    face_width = abs(
        right[0] - left[0]
    )

    face_height = abs(
        chin[1] - forehead[1]
    )

    piece = resize_jewellery(
        trim_transparent(jewellery),
        int(face_width * 0.32),
        max_height=int(face_height * 0.32)
    )

    center_x = (
        left[0] + right[0]
    ) // 2

    y = (
        forehead[1]
        + int(face_height * 0.015)
    )

    return overlay_image(
        person,
        piece,
        (
            center_x - piece.width // 2,
            y
        )
    )


# ==========================================================
# LOCAL JEWELLERY TRY-ON
# ==========================================================

def generate_jewellery_preview(
    person,
    jewellery,
    category
):

    if category not in VALID_CATEGORIES:
        raise ValueError(
            "Please select a valid jewellery category."
        )

    logger.info(
        "Starting local try-on: category=%s",
        category
    )

    points = get_face_landmarks(person)

    transparent = remove_background_opencv(
        jewellery
    )

    person = person.convert("RGBA")

    if category == "necklace":

        result = apply_necklace(
            person,
            transparent,
            points
        )

    elif category == "earrings":

        result = apply_earrings(
            person,
            transparent,
            points
        )

    else:

        result = apply_maang_tikka(
            person,
            transparent,
            points
        )

    return result.convert("RGB")


# ==========================================================
# PERFECT CORP API CONFIGURATION
# ==========================================================

PERFECT_CORP_BASE_URL = os.environ.get(
    "PERFECT_CORP_BASE_URL",
    "https://yce-api-01.makeupar.com"
).rstrip("/")

PERFECT_CORP_API_KEY = os.environ.get(
    "PERFECT_CORP_API_KEY",
    ""
).strip()

PERFECT_CORP_TIMEOUT = int(
    os.environ.get(
        "PERFECT_CORP_TIMEOUT",
        "180"
    )
)


# ==========================================================
# PERFECT CORP IMAGE HELPERS
# ==========================================================

def image_to_bytes(image, image_format):

    output = BytesIO()

    if image_format == "PNG":

        image.convert("RGBA").save(
            output,
            format="PNG",
            optimize=True
        )

        content_type = "image/png"
        extension = "png"

    else:

        image.convert("RGB").save(
            output,
            format="JPEG",
            quality=92,
            optimize=True
        )

        content_type = "image/jpeg"
        extension = "jpg"

    return (
        output.getvalue(),
        content_type,
        extension
    )


def perfect_corp_headers():

    if not PERFECT_CORP_API_KEY:
        raise RuntimeError(
            "PERFECT_CORP_API_KEY is not configured on the server."
        )

    return {
        "Authorization": (
            f"Bearer {PERFECT_CORP_API_KEY}"
        )
    }


# ==========================================================
# PERFECT CORP FILE UPLOAD
# ==========================================================

def upload_to_perfect_corp(
    image_bytes,
    content_type,
    extension,
    label
):

    filename = (
        f"{label}-{uuid.uuid4().hex}.{extension}"
    )

    metadata = {
        "files": [{
            "content_type": content_type,
            "file_name": filename,
            "file_size": len(image_bytes)
        }]
    }

    response = requests.post(
        f"{PERFECT_CORP_BASE_URL}/s2s/v2.0/file",
        headers={
            **perfect_corp_headers(),
            "Content-Type": "application/json"
        },
        json=metadata,
        timeout=30
    )

    response.raise_for_status()

    body = response.json()

    file_entries = (
        body.get("files")
        or (body.get("data") or {}).get("files")
    )

    if not file_entries:
        raise RuntimeError(
            f"Perfect Corp did not return upload details: {body}"
        )

    file_entry = file_entries[0]

    file_id = file_entry.get("file_id")

    upload_request = file_entry.get("requests")

    if isinstance(upload_request, list):

        upload_request = (
            upload_request[0]
            if upload_request
            else None
        )

    if not file_id or not upload_request:

        raise RuntimeError(
            "Perfect Corp upload response is incomplete."
        )

    upload_url = upload_request.get("url")

    upload_method = upload_request.get(
        "method",
        "PUT"
    ).upper()

    upload_headers = (
        upload_request.get("headers") or {}
    )

    if not upload_url:
        raise RuntimeError(
            "Perfect Corp did not provide a file upload URL."
        )

    upload_response = requests.request(
        upload_method,
        upload_url,
        data=image_bytes,
        headers=upload_headers,
        timeout=60
    )

    upload_response.raise_for_status()

    return file_id


# ==========================================================
# PERFECT CORP RESULT HELPERS
# ==========================================================

def find_result_url(value):

    if isinstance(value, dict):

        for key in (
            "url",
            "result_url",
            "image_url",
            "output_url"
        ):

            candidate = value.get(key)

            if (
                isinstance(candidate, str)
                and candidate.startswith(
                    ("https://", "http://")
                )
            ):
                return candidate

        for child in value.values():

            found = find_result_url(child)

            if found:
                return found

    elif isinstance(value, list):

        for child in value:

            found = find_result_url(child)

            if found:
                return found

    return None


def find_task_status(value):

    if isinstance(value, dict):

        for key in (
            "task_status",
            "taskStatus",
            "status"
        ):

            status = value.get(key)

            if (
                isinstance(status, str)
                and status.lower() in {
                    "success",
                    "succeeded",
                    "error",
                    "failed",
                    "running",
                    "processing",
                    "pending"
                }
            ):
                return status.lower()

        for child in value.values():

            status = find_task_status(child)

            if status:
                return status

    elif isinstance(value, list):

        for child in value:

            status = find_task_status(child)

            if status:
                return status

    return None


# ==========================================================
# PERFECT CORP VIRTUAL TRY-ON
# ==========================================================

def run_perfect_corp_try_on(
    person_image,
    jewellery_image,
    category
):

    if category not in {
        "necklace",
        "earrings"
    }:

        raise ValueError(
            "Perfect Corp integration supports necklace and earrings only."
        )

    # Prepare person image.
    person_bytes, person_type, person_ext = (
        image_to_bytes(
            person_image,
            "JPEG"
        )
    )

    # Prepare jewellery image.
    jewellery_bytes, jewellery_type, jewellery_ext = (
        image_to_bytes(
            jewellery_image,
            "PNG"
        )
    )

    # Upload person image.
    person_file_id = upload_to_perfect_corp(
        person_bytes,
        person_type,
        person_ext,
        "person"
    )

    # Upload jewellery image.
    jewellery_file_id = upload_to_perfect_corp(
        jewellery_bytes,
        jewellery_type,
        jewellery_ext,
        "jewellery"
    )

    # ------------------------------------------------------
    # CATEGORY-SPECIFIC PARAMETERS
    # ------------------------------------------------------

    if category == "necklace":

        endpoint_name = "necklace"

        parameters = {
            "necklace_need_remove_background": True,
            "necklace_shadow_intensity": 0.5,
            "necklace_ambient_light_intensity": 0.5
        }

    else:

        endpoint_name = "earring"

        # UPDATED:
        # Removed earring_anchor_point,
        # earring_wearing_location and earring_scale.
        # These fields were previously being sent as None,
        # which caused Perfect Corp to return HTTP 400.

        parameters = {
            "earring_is_right_ear": True,
            "earring_occluded_type": 0,
            "earring_shadow_intensity": 0.15,
            "earring_ambient_light_intensity": 1.0
        }

    # ------------------------------------------------------
    # CREATE PERFECT CORP TASK
    # ------------------------------------------------------

    task_url = (
        f"{PERFECT_CORP_BASE_URL}"
        f"/s2s/v2.0/task/2d-vto/{endpoint_name}"
    )

    payload = {
        "src_file_id": person_file_id,
        "ref_file_ids": [
            jewellery_file_id
        ],
        "source_info": {
            "name": person_file_id
        },
        "object_infos": [{
            "name": jewellery_file_id,
            "parameter": parameters
        }]
    }

    task_response = requests.post(
        task_url,
        headers={
            **perfect_corp_headers(),
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=45
    )

    # ------------------------------------------------------
    # ERROR LOGGING
    # ------------------------------------------------------

    if not task_response.ok:

        logger.error(
            "Perfect Corp task HTTP status: %s",
            task_response.status_code
        )

        logger.error(
            "Perfect Corp task error response: %s",
            task_response.text
        )

        logger.error(
            "Perfect Corp task request payload: %s",
            payload
        )

    task_response.raise_for_status()

    task_body = task_response.json()

    task_data = (
        task_body.get("data")
        or task_body
    )

    task_id = (
        task_data.get("task_id")
        if isinstance(task_data, dict)
        else None
    )

    if not task_id:

        raise RuntimeError(
            f"Perfect Corp did not return a task ID: {task_body}"
        )

    # ------------------------------------------------------
    # POLL TASK STATUS
    # ------------------------------------------------------

    status_url = (
        f"{task_url}/{task_id}"
    )

    deadline = (
        time.monotonic()
        + min(
            max(PERFECT_CORP_TIMEOUT, 30),
            240
        )
    )

    result_url = None
    last_body = None

    while time.monotonic() < deadline:

        status_response = requests.get(
            status_url,
            headers=perfect_corp_headers(),
            timeout=30
        )

        status_response.raise_for_status()

        last_body = status_response.json()

        result_url = find_result_url(
            last_body
        )

        task_status = find_task_status(
            last_body
        )

        if result_url:
            break

        if task_status in {
            "error",
            "failed"
        }:

            raise RuntimeError(
                f"Perfect Corp task failed: {last_body}"
            )

        time.sleep(2.5)

    if not result_url:

        raise TimeoutError(
            "Perfect Corp task did not return a result in time: "
            f"{last_body}"
        )

    # ------------------------------------------------------
    # DOWNLOAD GENERATED IMAGE
    # ------------------------------------------------------

    image_response = requests.get(
        result_url,
        timeout=60
    )

    image_response.raise_for_status()

    try:

        result = Image.open(
            BytesIO(image_response.content)
        )

        result.load()

        return result.convert("RGB")

    except (
        UnidentifiedImageError,
        OSError
    ) as exc:

        raise RuntimeError(
            "Perfect Corp returned a result that was not a readable image."
        ) from exc


# ==========================================================
# FLASK ROUTES
# ==========================================================

@app.route("/")
@app.route("/jewellery")
def home():

    return render_template(
        "Jewellery_try_on.html"
    )


@app.route("/health")
def health():

    return jsonify({
        "status": "ok"
    }), 200


# ==========================================================
# REMOVE BACKGROUND API
# ==========================================================

@app.route(
    "/api/remove-background",
    methods=["POST"]
)
def remove_background_route():

    try:

        jewellery = load_uploaded_image(
            request.files.get("jewellery_photo"),
            preserve_alpha=True
        )

        result = remove_background_opencv(
            jewellery
        )

        output = BytesIO()

        result.save(
            output,
            format="PNG"
        )

        output.seek(0)

        return send_file(
            output,
            mimetype="image/png",
            download_name="jewellery_transparent.png"
        )

    except ValueError as exc:

        return api_error(
            str(exc),
            400
        )

    except Exception:

        logger.exception(
            "Background-removal endpoint failed"
        )

        return api_error(
            "Background removal failed. Please try another image.",
            500
        )


# ==========================================================
# JEWELLERY TRY-ON API
# ==========================================================

@app.route(
    "/api/jewellery-try-on",
    methods=["POST"]
)
def jewellery_try_on():

    try:

        category = (
            request.form.get(
                "category",
                ""
            )
            .strip()
            .lower()
        )

        if category not in VALID_CATEGORIES:

            raise ValueError(
                "Please select necklace, earrings or maang tikka before generating."
            )

        # Load person image.
        person = load_uploaded_image(
            request.files.get("person_photo"),
            preserve_alpha=False
        )

        # Load jewellery image.
        jewellery = load_uploaded_image(
            request.files.get("jewellery_photo"),
            preserve_alpha=True
        )

        logger.info(
            "Request accepted: category=%s "
            "person=%sx%s jewellery=%sx%s",
            category,
            person.width,
            person.height,
            jewellery.width,
            jewellery.height
        )

        # --------------------------------------------------
        # PERFECT CORP API FOR NECKLACE AND EARRINGS
        # --------------------------------------------------

        if (
            category in {"necklace", "earrings"}
            and PERFECT_CORP_API_KEY
        ):

            try:

                logger.info(
                    "Trying Perfect Corp API: category=%s",
                    category
                )

                result = run_perfect_corp_try_on(
                    person,
                    jewellery,
                    category
                )

                logger.info(
                    "Perfect Corp API succeeded: category=%s",
                    category
                )

            except Exception as api_exc:

                logger.exception(
                    "Perfect Corp failed for %s; "
                    "falling back to existing local logic: %s",
                    category,
                    api_exc
                )

                result = generate_jewellery_preview(
                    person,
                    jewellery,
                    category
                )

        else:

            # Maang tikka continues using existing local logic.
            result = generate_jewellery_preview(
                person,
                jewellery,
                category
            )

        # --------------------------------------------------
        # SAVE RESULT
        # --------------------------------------------------

        filename = (
            f"{uuid.uuid4().hex}.jpg"
        )

        output_path = (
            GENERATED_DIR / filename
        )

        result.save(
            output_path,
            format="JPEG",
            quality=90,
            optimize=True
        )

        result_url = url_for(
            "static",
            filename=f"generated/{filename}"
        )

        logger.info(
            "Try-on completed: category=%s file=%s",
            category,
            filename
        )

        return jsonify({
            "success": True,
            "result_url": result_url,
            "message": "Jewellery try-on completed successfully."
        }), 200

    except ValueError as exc:

        logger.warning(
            "Try-on validation/processing message: %s",
            exc
        )

        return api_error(
            str(exc),
            400
        )

    except Exception:

        logger.exception(
            "Jewellery try-on endpoint failed"
        )

        return api_error(
            "The server could not process these images. "
            "Please try smaller or clearer images.",
            500
        )


# ==========================================================
# ERROR HANDLERS
# ==========================================================

@app.errorhandler(413)
def request_too_large(_error):

    return api_error(
        "The total upload is too large. "
        "Each image must be 5 MB or smaller.",
        413
    )


@app.errorhandler(404)
def not_found(_error):

    if request.path.startswith("/api/"):

        return api_error(
            "API endpoint not found.",
            404
        )

    return "Not found", 404


# ==========================================================
# RUN APPLICATION
# ==========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(
            os.environ.get("PORT", 5000)
        ),
        debug=False
    )




