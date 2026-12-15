
import os
import uuid
import logging
import threading
from io import BytesIO
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from PIL import (
    Image,
    ImageOps,
    ImageFilter,
    UnidentifiedImageError
)

from flask import (
    Flask,
    jsonify,
    request,
    render_template,
    send_file,
    url_for
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

cv2.setNumThreads(1)

BASE_DIR = Path(__file__).resolve().parent

GENERATED_DIR = BASE_DIR / "static" / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

MAX_FILE_SIZE = 5 * 1024 * 1024
MAX_IMAGE_DIMENSION = 720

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
# 2. API ERROR RESPONSE
# ==========================================================

def api_error(message, status=400):

    return jsonify({
        "success": False,
        "error": message,
        "message": message
    }), status


# ==========================================================
# 3. IMAGE UPLOAD AND VALIDATION
# ==========================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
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
        raise ValueError(
            "Each image must be 5 MB or smaller."
        )

    try:

        image = Image.open(BytesIO(raw))

        image = ImageOps.exif_transpose(image)

        image.load()

        if preserve_alpha:
            image = image.convert("RGBA")
        else:
            image = image.convert("RGB")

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
# 4. MEDIAPIPE FACE DETECTION
# ==========================================================

def get_face_mesh():

    global face_mesh

    if face_mesh is None:

        with face_mesh_lock:

            if face_mesh is None:

                logger.info("Initializing MediaPipe Face Mesh")

                face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5
                )

                logger.info("MediaPipe initialized successfully")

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

    height, width = rgb.shape[:2]

    face = results.multi_face_landmarks[0].landmark

    indices = (
        10,    # Forehead
        152,   # Chin
        234,   # Left cheek
        454,   # Right cheek
        127,   # Left temple-side landmark
        356,   # Right temple-side landmark
        168,   # Nose bridge
        6,
        107,   # Left eyebrow landmark
        336    # Right eyebrow landmark
    )

    points = {}

    for index in indices:

        landmark = face[index]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        x = max(0, min(width - 1, x))
        y = max(0, min(height - 1, y))

        points[index] = (x, y)

    return points


# ==========================================================
# 5. JEWELLERY BACKGROUND REMOVAL
# ==========================================================

def alpha_bbox(image):

    alpha = image.getchannel("A")

    bbox = alpha.getbbox()

    if bbox is None:

        raise ValueError(
            "No visible jewellery found in the uploaded image."
        )

    return bbox


def remove_background_opencv(image):

    """
    Removes the background using GrabCut.

    Existing transparent PNG images retain their transparency.
    """

    image = image.convert("RGBA")

    alpha = image.getchannel("A")

    # Preserve existing transparency.

    if alpha.getextrema()[0] < 255:

        return image.crop(alpha_bbox(image))

    rgb = np.asarray(
        image.convert("RGB")
    )

    bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    height, width = bgr.shape[:2]

    if width < 30 or height < 30:

        raise ValueError(
            "The jewellery image is too small."
        )

    margin_x = max(1, int(width * 0.03))
    margin_y = max(1, int(height * 0.03))

    rect = (
        margin_x,
        margin_y,
        max(1, width - 2 * margin_x),
        max(1, height - 2 * margin_y)
    )

    mask = np.zeros(
        (height, width),
        np.uint8
    )

    bg_model = np.zeros(
        (1, 65),
        np.float64
    )

    fg_model = np.zeros(
        (1, 65),
        np.float64
    )

    try:

        cv2.grabCut(
            bgr,
            mask,
            rect,
            bg_model,
            fg_model,
            3,
            cv2.GC_INIT_WITH_RECT
        )

    except cv2.error:

        logger.exception("GrabCut failed")

        raise ValueError(
            "Could not remove the jewellery background. "
            "Try a clearer image or transparent PNG."
        )

    foreground = np.where(
        (mask == cv2.GC_FGD)
        | (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    # Remove small noise without aggressively destroying details.

    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    # Slightly soften the boundary.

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

    return result.crop(alpha_bbox(result))


# ==========================================================
# 6. JEWELLERY IMAGE UTILITIES
# ==========================================================

def trim_transparent(image, padding=2):

    image = image.convert("RGBA")

    bbox = image.getchannel("A").getbbox()

    if bbox is None:

        raise ValueError(
            "No visible jewellery was detected."
        )

    left, top, right, bottom = bbox

    left = max(0, left - padding)
    top = max(0, top - padding)

    right = min(image.width, right + padding)
    bottom = min(image.height, bottom + padding)

    return image.crop(
        (left, top, right, bottom)
    )


def resize_jewellery(
    jewellery,
    target_width,
    max_height=None
):

    target_width = max(
        1,
        min(int(target_width), MAX_IMAGE_DIMENSION)
    )

    scale = target_width / max(1, jewellery.width)

    target_height = max(
        1,
        int(jewellery.height * scale)
    )

    if max_height and target_height > max_height:

        scale = max_height / max(1, jewellery.height)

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


def rotate_jewellery(image, angle):

    if abs(angle) < 0.5:
        return image

    return image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True
    )


# ==========================================================
# 7. SOFT SHADOW AND IMAGE COMPOSITING
# ==========================================================

def overlay_image(background, overlay, position):

    """
    Adds jewellery to the person image.

    A subtle blurred shadow helps reduce the flat cutout appearance.
    """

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

    clipped = overlay.crop(
        (
            left - x,
            top - y,
            right - x,
            bottom - y
        )
    )

    # Create a subtle shadow from the jewellery alpha.

    shadow_alpha = clipped.getchannel("A")

    shadow_alpha = shadow_alpha.filter(
        ImageFilter.GaussianBlur(radius=2)
    )

    shadow_alpha = shadow_alpha.point(
        lambda value: int(value * 0.20)
    )

    shadow = Image.new(
        "RGBA",
        clipped.size,
        (25, 15, 10, 0)
    )

    shadow.putalpha(shadow_alpha)

    # Shadow is offset slightly downward.

    shadow_x = min(
        max(0, left),
        background.width - shadow.width
    )

    shadow_y = min(
        max(0, top + 2),
        background.height - shadow.height
    )

    background.alpha_composite(
        shadow,
        (shadow_x, shadow_y)
    )

    background.alpha_composite(
        clipped,
        (left, top)
    )

    return background


# ==========================================================
# 8. EARRING PAIR SEPARATION
# ==========================================================

def find_components(image, min_area_ratio=0.001):

    alpha = np.asarray(
        image.getchannel("A")
    )

    binary = (
        alpha > 70
    ).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        8
    )

    min_area = max(
        15,
        int(
            binary.shape[0] * binary.shape[1] * min_area_ratio
        )
    )

    components = []

    for label in range(1, count):

        x, y, width, height, area = stats[label]

        if area < min_area:
            continue

        crop = image.crop(
            (
                x,
                y,
                x + width,
                y + height
            )
        )

        components.append({
            "area": area,
            "x": x,
            "y": y,
            "image": crop
        })

    components.sort(
        key=lambda item: item["x"]
    )

    return components


def separate_earring_pair(jewellery):

    """
    Attempts to identify two separate earrings.

    If the image contains one earring, the second is mirrored.

    This remains a heuristic: touching earrings may not be
    automatically separable.
    """

    jewellery = trim_transparent(jewellery)

    components = find_components(jewellery)

    if len(components) >= 2:

        largest = sorted(
            components,
            key=lambda item: item["area"],
            reverse=True
        )[:2]

        largest.sort(
            key=lambda item: item["x"]
        )

        first = largest[0]
        second = largest[1]

        area_ratio = (
            min(first["area"], second["area"])
            /
            max(first["area"], second["area"])
        )

        gap = (
            second["x"]
            -
            (
                first["x"]
                + first["image"].width
            )
        )

        if area_ratio >= 0.28 and gap >= -3:

            return (
                trim_transparent(first["image"]),
                trim_transparent(second["image"]),
                True
            )

    # Try splitting a wide product image at the centre.

    if jewellery.width >= jewellery.height * 1.35:

        middle = jewellery.width // 2

        left_image = jewellery.crop(
            (0, 0, middle, jewellery.height)
        )

        right_image = jewellery.crop(
            (
                middle,
                0,
                jewellery.width,
                jewellery.height
            )
        )

        left_bbox = left_image.getchannel("A").getbbox()

        right_bbox = right_image.getchannel("A").getbbox()

        if left_bbox and right_bbox:

            left_image = left_image.crop(left_bbox)

            right_image = right_image.crop(right_bbox)

            if left_image.width > 3 and right_image.width > 3:

                return (
                    left_image,
                    right_image,
                    True
                )

    # Single earring fallback.

    return (
        jewellery,
        jewellery.transpose(
            Image.Transpose.FLIP_LEFT_RIGHT
        ),
        False
    )


# ==========================================================
# 9. EARRING PLACEMENT
# ==========================================================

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

    first, second, is_pair = separate_earring_pair(
        jewellery
    )

    target_width = max(
        16,
        int(face_width * 0.20)
    )

    max_height = max(
        20,
        int(face_height * 0.32)
    )

    first = resize_jewellery(
        first,
        target_width,
        max_height
    )

    second = resize_jewellery(
        second,
        target_width,
        max_height
    )

    # Estimate face tilt.

    tilt = np.degrees(
        np.arctan2(
            right_face[1] - left_face[1],
            right_face[0] - left_face[0]
        )
    )

    first = rotate_jewellery(first, tilt)
    second = rotate_jewellery(second, -tilt)

    # FaceMesh cheek landmarks are not actual ear landmarks.
    # These are approximate placement anchors.

    ear_y = int(
        (
            left_face[1]
            + right_face[1]
        ) / 2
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

    result = overlay_image(
        person,
        first,
        (left_x, ear_y)
    )

    result = overlay_image(
        result,
        second,
        (right_x, ear_y)
    )

    logger.info(
        "Earrings processed. Pair detected: %s",
        is_pair
    )

    return result


# ==========================================================
# 10. NECKLACE PLACEMENT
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

    # Resize necklace relative to face size.

    target_width = int(
        face_width * 1.38
    )

    piece = resize_jewellery(
        trim_transparent(jewellery),
        target_width,
        max_height=int(face_height * 0.72)
    )

    # Position below chin, towards the upper neck/chest.

    top_y = (
        chin[1]
        + int(face_height * 0.10)
    )

    # Small rotation to account for head tilt.

    tilt = np.degrees(
        np.arctan2(
            right[1] - left[1],
            right[0] - left[0]
        )
    )

    piece = rotate_jewellery(
        piece,
        tilt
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
# 11. MAANG TIKKA PLACEMENT - UPDATED
# ==========================================================

def apply_maang_tikka(person, jewellery, points):

    # Inner eyebrow landmarks

    left_brow = points[107]
    right_brow = points[336]

    # Calculate midpoint between the eyebrows.

    center_x = (
        left_brow[0] + right_brow[0]
    ) // 2

    brow_y = (
        left_brow[1] + right_brow[1]
    ) // 2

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

    # Resize maang tikka according to face size.

    piece = resize_jewellery(
        trim_transparent(jewellery),
        int(face_width * 0.32),
        max_height=int(face_height * 0.32)
    )

    # Keep pendant aligned with the space between eyebrows.
    # The chain extends upwards towards the forehead.

    top_y = (
        brow_y
        - piece.height
        + int(piece.height * 0.05)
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
# 12. MAIN JEWELLERY PROCESSING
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
        "Starting try-on: category=%s",
        category
    )

    # Detect face.

    points = get_face_landmarks(person)

    # Remove jewellery background.

    transparent = remove_background_opencv(
        jewellery
    )

    person = person.convert("RGBA")

    # Process according to selected category.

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

    elif category == "maang_tikka":

        result = apply_maang_tikka(
            person,
            transparent,
            points
        )

    else:

        raise ValueError(
            "Unsupported jewellery category."
        )

    return result.convert("RGB")


# ==========================================================
# 13. FRONTEND ROUTES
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
# 14. BACKGROUND REMOVAL API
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
            "Background removal failed"
        )

        return api_error(
            "Background removal failed. Please try another image.",
            500
        )


# ==========================================================
# 15. MAIN JEWELLERY TRY-ON API
# ==========================================================

@app.route(
    "/api/jewellery-try-on",
    methods=["POST"]
)
def jewellery_try_on():

    try:

        category = request.form.get(
            "category",
            ""
        ).strip().lower()

        if category not in VALID_CATEGORIES:

            raise ValueError(
                "Please select necklace, earrings or maang tikka."
            )

        person = load_uploaded_image(
            request.files.get("person_photo"),
            preserve_alpha=False
        )

        jewellery = load_uploaded_image(
            request.files.get("jewellery_photo"),
            preserve_alpha=True
        )

        logger.info(
            "Request accepted: category=%s person=%sx%s jewellery=%sx%s",
            category,
            person.width,
            person.height,
            jewellery.width,
            jewellery.height
        )

        result = generate_jewellery_preview(
            person,
            jewellery,
            category
        )

        filename = (
            f"{uuid.uuid4().hex}.jpg"
        )

        output_path = (
            GENERATED_DIR / filename
        )

        result.save(
            output_path,
            format="JPEG",
            quality=92,
            optimize=True
        )

        result_url = url_for(
            "static",
            filename=f"generated/{filename}"
        )

        logger.info(
            "Try-on completed: %s",
            filename
        )

        return jsonify({
            "success": True,
            "result_url": result_url,
            "message": "Jewellery try-on completed successfully."
        }), 200

    except ValueError as exc:

        logger.warning(
            "Try-on validation error: %s",
            exc
        )

        return api_error(
            str(exc),
            400
        )

    except Exception:

        logger.exception(
            "Jewellery try-on processing failed"
        )

        return api_error(
            "The server could not process these images. "
            "Please try smaller or clearer images.",
            500
        )


# ==========================================================
# 16. ERROR HANDLERS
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
# 17. START APPLICATION
# ==========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(
            os.environ.get("PORT", 5000)
        ),
        debug=False
    )
