import os
import uuid
import logging
from io import BytesIO
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from PIL import Image, ImageOps
from flask import (
    Flask,
    jsonify,
    request,
    render_template,
    send_from_directory,
    send_file,
    url_for
)


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
GENERATED_DIR = BASE_DIR / "generated"

GENERATED_DIR.mkdir(exist_ok=True)

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_DIMENSION = 1200

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==================================================
# MEDIAPIPE INITIALIZATION
# ==================================================

logger.info("Loading MediaPipe Face Mesh...")

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

logger.info("MediaPipe Face Mesh loaded successfully.")


# ==================================================
# IMAGE VALIDATION
# ==================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def load_uploaded_image(file, preserve_alpha=False):

    if not file or not file.filename:
        raise ValueError("Please upload an image.")

    if not allowed_file(file.filename):
        raise ValueError("Only JPG, JPEG, PNG and WEBP are supported.")

    image_bytes = file.read(MAX_FILE_SIZE + 1)

    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    if len(image_bytes) > MAX_FILE_SIZE:
        raise ValueError("Each image must be smaller than 10 MB.")

    try:

        image = Image.open(BytesIO(image_bytes))
        image.load()

        image = ImageOps.exif_transpose(image)

        if preserve_alpha:
            image = image.convert("RGBA")
        else:
            image = image.convert("RGB")

        image.thumbnail(
            (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION),
            Image.Resampling.LANCZOS
        )

        return image

    except Exception as error:

        logger.exception("Image loading error: %s", error)

        raise ValueError("Invalid image file.")


# ==================================================
# OPENCV BACKGROUND REMOVAL
# ==================================================

def remove_background_opencv(image):

    """
    Attempts to remove a mostly plain background using
    OpenCV GrabCut.

    This is an approximate segmentation method, not
    an AI background-removal model.
    """

    image = image.convert("RGBA")

    # Already transparent? Keep the existing alpha.
    alpha = image.getchannel("A")

    if alpha.getextrema()[0] < 255:

        bbox = alpha.getbbox()

        if not bbox:
            raise ValueError("No visible jewellery found.")

        return image.crop(bbox)

    # Convert image into OpenCV format.
    rgb = np.array(image.convert("RGB"))

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    height, width = bgr.shape[:2]

    if width < 30 or height < 30:
        raise ValueError("Jewellery image is too small.")

    # GrabCut requires a rectangle around the foreground.
    margin_x = max(1, int(width * 0.04))
    margin_y = max(1, int(height * 0.04))

    rect = (
        margin_x,
        margin_y,
        max(1, width - 2 * margin_x),
        max(1, height - 2 * margin_y)
    )

    mask = np.zeros((height, width), np.uint8)

    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)

    try:

        cv2.grabCut(
            bgr,
            mask,
            rect,
            background_model,
            foreground_model,
            3,
            cv2.GC_INIT_WITH_RECT
        )

    except cv2.error as error:

        logger.exception("OpenCV GrabCut failed: %s", error)

        raise ValueError(
            "Could not process this image. Try a jewellery photo "
            "with a plain background."
        )

    # Extract foreground and probable foreground.
    foreground_mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    # Remove tiny isolated noise while retaining thin details.
    kernel = np.ones((3, 3), np.uint8)

    foreground_mask = cv2.morphologyEx(
        foreground_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    # Slightly soften the edge.
    foreground_mask = cv2.GaussianBlur(
        foreground_mask,
        (3, 3),
        0
    )

    # Create RGBA output.
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)

    rgba[:, :, 3] = foreground_mask

    result = Image.fromarray(rgba, "RGBA")

    bbox = result.getchannel("A").getbbox()

    if not bbox:
        raise ValueError(
            "Background removal failed. Try a clearer image."
        )

    result = result.crop(bbox)

    return result


# ==================================================
# FACE LANDMARK DETECTION
# ==================================================

def get_face_landmarks(person_image):

    rgb_image = np.array(person_image.convert("RGB"))

    results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:

        raise ValueError(
            "No face detected. Please upload a clear front-facing photo."
        )

    height, width = rgb_image.shape[:2]

    landmarks = results.multi_face_landmarks[0].landmark

    points = {}

    for index in [10, 152, 168, 234, 454]:

        landmark = landmarks[index]

        points[index] = (
            int(landmark.x * width),
            int(landmark.y * height)
        )

    return points


# ==================================================
# JEWELLERY OVERLAY
# ==================================================

def overlay_image(background, overlay, position):

    background = background.convert("RGBA")
    overlay = overlay.convert("RGBA")

    x, y = position

    left = max(0, x)
    top = max(0, y)

    right = min(background.width, x + overlay.width)
    bottom = min(background.height, y + overlay.height)

    if left >= right or top >= bottom:
        return background

    cropped_overlay = overlay.crop((
        left - x,
        top - y,
        right - x,
        bottom - y
    ))

    background.alpha_composite(
        cropped_overlay,
        (left, top)
    )

    return background


def resize_jewellery(jewellery_image, target_width):

    original_width, original_height = jewellery_image.size

    if original_width <= 0:
        raise ValueError("Invalid jewellery image.")

    ratio = target_width / original_width

    target_height = max(
        1,
        int(original_height * ratio)
    )

    return jewellery_image.resize(
        (max(1, int(target_width)), target_height),
        Image.Resampling.LANCZOS
    )


# ==================================================
# NECKLACE PLACEMENT
# ==================================================

def apply_necklace(person_image, jewellery_image, landmarks):

    left_face = landmarks[234]
    right_face = landmarks[454]
    chin = landmarks[152]
    forehead = landmarks[10]

    face_width = abs(right_face[0] - left_face[0])

    face_height = abs(chin[1] - forehead[1])

    target_width = int(face_width * 1.45)

    necklace = resize_jewellery(
        jewellery_image,
        target_width
    )

    center_x = (left_face[0] + right_face[0]) // 2

    position_x = center_x - necklace.width // 2

    position_y = chin[1] + int(face_height * 0.10)

    return overlay_image(
        person_image,
        necklace,
        (position_x, position_y)
    )


# ==================================================
# EARRINGS PLACEMENT
# ==================================================

def apply_earrings(person_image, jewellery_image, landmarks):

    left_face = landmarks[234]
    right_face = landmarks[454]

    forehead = landmarks[10]
    chin = landmarks[152]

    face_width = abs(right_face[0] - left_face[0])

    face_height = abs(chin[1] - forehead[1])

    target_width = int(face_width * 0.32)

    left_earring = resize_jewellery(
        jewellery_image,
        target_width
    )

    right_earring = left_earring.transpose(
        Image.Transpose.FLIP_LEFT_RIGHT
    )

    left_x = left_face[0] - int(left_earring.width * 0.65)

    right_x = right_face[0] - int(right_earring.width * 0.35)

    ear_y = int(
        (left_face[1] + right_face[1]) / 2
        - face_height * 0.02
    )

    person_image = overlay_image(
        person_image,
        left_earring,
        (left_x, ear_y)
    )

    person_image = overlay_image(
        person_image,
        right_earring,
        (right_x, ear_y)
    )

    return person_image


# ==================================================
# MAANG TIKKA PLACEMENT
# ==================================================

def apply_maang_tikka(person_image, jewellery_image, landmarks):

    left_face = landmarks[234]
    right_face = landmarks[454]

    forehead = landmarks[10]
    chin = landmarks[152]

    face_width = abs(right_face[0] - left_face[0])

    face_height = abs(chin[1] - forehead[1])

    target_width = int(face_width * 0.42)

    maang_tikka = resize_jewellery(
        jewellery_image,
        target_width
    )

    center_x = (left_face[0] + right_face[0]) // 2

    position_x = center_x - maang_tikka.width // 2

    position_y = forehead[1] - int(face_height * 0.05)

    return overlay_image(
        person_image,
        maang_tikka,
        (position_x, position_y)
    )


# ==================================================
# GENERATE TRY-ON RESULT
# ==================================================

def generate_jewellery_preview(
    person_image,
    jewellery_image,
    category
):

    landmarks = get_face_landmarks(person_image)

    # The jewellery image should already be transparent.
    # This also handles transparent PNG uploads directly.
    transparent_jewellery = remove_background_opencv(
        jewellery_image
    )

    person_image = person_image.convert("RGBA")

    if category == "necklace":

        result = apply_necklace(
            person_image,
            transparent_jewellery,
            landmarks
        )

    elif category == "earrings":

        result = apply_earrings(
            person_image,
            transparent_jewellery,
            landmarks
        )

    elif category == "maang_tikka":

        result = apply_maang_tikka(
            person_image,
            transparent_jewellery,
            landmarks
        )

    else:

        raise ValueError("Invalid jewellery category.")

    return result.convert("RGB")


# ==================================================
# HOME PAGE
# ==================================================

@app.route("/")
def home():

    return render_template("Jewellery_try_on.html")


@app.route("/jewellery")
def jewellery():

    return render_template("Jewellery_try_on.html")


# ==================================================
# AUTOMATIC BACKGROUND REMOVAL API
# ==================================================

@app.route("/api/remove-background", methods=["POST"])
def remove_background_route():

    try:

        jewellery_file = request.files.get("jewellery_photo")

        if not jewellery_file:
            raise ValueError("Please upload a jewellery image.")

        jewellery_image = load_uploaded_image(
            jewellery_file,
            preserve_alpha=True
        )

        result = remove_background_opencv(jewellery_image)

        output = BytesIO()

        result.save(output, format="PNG")

        output.seek(0)

        return send_file(
            output,
            mimetype="image/png",
            download_name="jewellery_transparent.png"
        )

    except ValueError as error:

        return jsonify({
            "success": False,
            "message": str(error)
        }), 400

    except Exception as error:

        logger.exception(
            "Background removal error: %s",
            error
        )

        return jsonify({
            "success": False,
            "message": "Background removal failed. Please try another image."
        }), 500


# ==================================================
# JEWELLERY TRY-ON API
# ==================================================

@app.route("/api/jewellery-try-on", methods=["POST"])
def jewellery_try_on():

    try:

        person_file = request.files.get("person_photo")

        jewellery_file = request.files.get("jewellery_photo")

        category = request.form.get(
            "category",
            ""
        ).strip().lower()

        if not person_file or not jewellery_file:

            raise ValueError(
                "Please upload both your photo and jewellery photo."
            )

        if category not in [
            "necklace",
            "earrings",
            "maang_tikka"
        ]:

            raise ValueError("Please select a valid jewellery category.")

        person_image = load_uploaded_image(
            person_file,
            preserve_alpha=False
        )

        jewellery_image = load_uploaded_image(
            jewellery_file,
            preserve_alpha=True
        )

        result_image = generate_jewellery_preview(
            person_image,
            jewellery_image,
            category
        )

        filename = f"{uuid.uuid4().hex}.jpg"

        output_path = GENERATED_DIR / filename

        result_image.save(
            output_path,
            format="JPEG",
            quality=90
        )

        result_url = url_for(
            "generated_file",
            filename=filename
        )

        return jsonify({
            "success": True,
            "result_url": result_url,
            "message": "Jewellery try-on completed successfully."
        })

    except ValueError as error:

        return jsonify({
            "success": False,
            "message": str(error)
        }), 400

    except Exception as error:

        logger.exception(
            "Jewellery try-on failed: %s",
            error
        )

        return jsonify({
            "success": False,
            "message": "Something went wrong while processing your images."
        }), 500


# ==================================================
# GENERATED IMAGE ROUTE
# ==================================================

@app.route("/generated/<filename>")
def generated_file(filename):

    return send_from_directory(
        GENERATED_DIR,
        filename
    )


# ==================================================
# ERROR HANDLING
# ==================================================

@app.errorhandler(413)
def request_entity_too_large(error):

    return jsonify({
        "success": False,
        "message": "Uploaded files are too large. Maximum size is 10 MB per image."
    }), 413


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
