import os
import uuid
import logging
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from PIL import Image, ImageOps, ImageFilter
from flask import (
    Flask, request, jsonify, render_template,
    url_for
)

# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "static" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_CATEGORIES = {
    "necklace", "earrings", "maang_tikka"
}

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

# ---------------- IMAGE INPUT ----------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def load_image(file):
    if not file or not file.filename:
        raise ValueError("Please upload an image.")

    if not allowed_file(file.filename):
        raise ValueError("Unsupported image format.")

    raw = file.read()

    if not raw:
        raise ValueError("Uploaded image is empty.")

    try:
        image = Image.open(BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        image.load()

        if image.width < 100 or image.height < 100:
            raise ValueError("Image resolution is too small.")

        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)

        return image.convert("RGBA")

    except ValueError:
        raise
    except Exception:
        raise ValueError("Invalid or corrupted image.")


# ---------------- JEWELLERY BACKGROUND ----------------

def remove_jewellery_background(image):
    """
    Uses rembg when installed.
    If it is unavailable, preserves the existing image.
    """

    try:
        from rembg import remove

        result = remove(image)
        return result.convert("RGBA")

    except ImportError:
        logger.warning("rembg is unavailable; preserving original background.")
        return image.convert("RGBA")

    except Exception as error:
        logger.exception("Background removal failed: %s", error)
        return image.convert("RGBA")


# ---------------- FACE LANDMARK DETECTION ----------------

def detect_face_landmarks(image):
    rgb = np.array(image.convert("RGB"))

    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        raise ValueError(
            "No face detected. Please upload a clear front-facing photo."
        )

    height, width = rgb.shape[:2]

    points = result.multi_face_landmarks[0].landmark

    def get_point(index):
        point = points[index]

        return (
            int(np.clip(point.x * width, 0, width - 1)),
            int(np.clip(point.y * height, 0, height - 1))
        )

    return {
        "forehead": get_point(10),
        "chin": get_point(152),
        "left_cheek": get_point(234),
        "right_cheek": get_point(454),
        "left_eye": get_point(33),
        "right_eye": get_point(263),
        "nose": get_point(1),
        "nose_bridge": get_point(168)
    }


# ---------------- IMAGE PROCESSING ----------------

def trim_transparent(image):
    image = image.convert("RGBA")

    alpha = image.getchannel("A")
    bbox = alpha.getbbox()

    if bbox:
        return image.crop(bbox)

    return image


def resize_jewellery(image, width, height=None):
    image = trim_transparent(image)

    if image.width == 0 or image.height == 0:
        raise ValueError("Jewellery image is empty.")

    if height is None:
        height = image.height * width / image.width

    ratio = min(width / image.width, height / image.height)

    new_size = (
        max(1, int(image.width * ratio)),
        max(1, int(image.height * ratio))
    )

    return image.resize(new_size, Image.Resampling.LANCZOS)


def rotate_jewellery(image, angle):
    return image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True
    )


# ---------------- REALISTIC COMPOSITING ----------------

def overlay_image(background, foreground, x, y):
    """
    Adds soft shadows and alpha-blends jewellery.
    Coordinates represent the top-left of the jewellery.
    """

    background = background.convert("RGBA")
    foreground = foreground.convert("RGBA")

    bg = np.array(background)
    fg = np.array(foreground)

    bh, bw = bg.shape[:2]
    fh, fw = fg.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(bw, x + fw)
    y2 = min(bh, y + fh)

    if x1 >= x2 or y1 >= y2:
        return background

    fx1 = x1 - x
    fy1 = y1 - y
    fx2 = fx1 + (x2 - x1)
    fy2 = fy1 + (y2 - y1)

    crop = fg[fy1:fy2, fx1:fx2].copy()

    alpha = crop[:, :, 3].astype(np.float32) / 255.0

    # Soft shadow underneath jewellery
    shadow_alpha = cv2.GaussianBlur(
        alpha,
        (0, 0),
        sigmaX=5,
        sigmaY=5
    ) * 0.20

    region = bg[y1:y2, x1:x2].astype(np.float32)

    shadow_color = np.zeros_like(region[:, :, :3])

    region[:, :, :3] = (
        region[:, :, :3] * (1 - shadow_alpha[:, :, None])
        + shadow_color * shadow_alpha[:, :, None]
    )

    # Alpha blending
    jewellery_rgb = crop[:, :, :3].astype(np.float32)

    region[:, :, :3] = (
        jewellery_rgb * alpha[:, :, None]
        + region[:, :, :3] * (1 - alpha[:, :, None])
    )

    bg[y1:y2, x1:x2] = np.clip(region, 0, 255).astype(np.uint8)

    return Image.fromarray(bg, "RGBA")


# ---------------- FACE ANGLE ----------------

def calculate_face_angle(landmarks):
    left = landmarks["left_eye"]
    right = landmarks["right_eye"]

    dx = right[0] - left[0]
    dy = right[1] - left[1]

    return np.degrees(np.arctan2(dy, dx))


def calculate_face_width(landmarks):
    left = landmarks["left_cheek"]
    right = landmarks["right_cheek"]

    return abs(right[0] - left[0])


# ---------------- PERSPECTIVE TRANSFORMATION ----------------

def perspective_transform(image, target_width, target_height, tilt=0):
    """
    Applies a mild perspective transformation.
    It is a geometric approximation, not 3D reconstruction.
    """

    image = image.convert("RGBA")

    image = resize_jewellery(
        image,
        target_width,
        target_height
    )

    source = np.array(image)
    height, width = source.shape[:2]

    # Slightly adjust the top and bottom widths.
    inset = int(width * 0.035)

    source_points = np.float32([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ])

    destination_points = np.float32([
        [inset, 0],
        [width - inset, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ])

    matrix = cv2.getPerspectiveTransform(
        source_points,
        destination_points
    )

    transformed = cv2.warpPerspective(
        source,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    result = Image.fromarray(transformed, "RGBA")

    if abs(tilt) > 0.5:
        result = rotate_jewellery(result, tilt)

    return result


# ---------------- EARRINGS ----------------

def apply_earrings(person, jewellery, landmarks):
    face_width = calculate_face_width(landmarks)

    angle = calculate_face_angle(landmarks)

    # These are approximate cheek-side anchors,
    # not actual ear landmarks.
    left_anchor = landmarks["left_cheek"]
    right_anchor = landmarks["right_cheek"]

    target_width = int(face_width * 0.18)

    earring = resize_jewellery(
        jewellery,
        target_width,
        int(target_width * 1.5)
    )

    earring = rotate_jewellery(earring, angle)

    # Approximate vertical position below cheek-side anchor.
    offset_y = int(face_width * 0.08)

    left_x = left_anchor[0] - earring.width // 2
    left_y = left_anchor[1] + offset_y

    right_x = right_anchor[0] - earring.width // 2
    right_y = right_anchor[1] + offset_y

    # The second earring is mirrored for a single-piece image.
    mirrored = earring.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    person = overlay_image(
        person, earring, left_x, left_y
    )

    person = overlay_image(
        person, mirrored, right_x, right_y
    )

    return person


# ---------------- NECKLACE ----------------

def apply_necklace(person, jewellery, landmarks):
    face_width = calculate_face_width(landmarks)

    angle = calculate_face_angle(landmarks)

    target_width = int(face_width * 1.35)
    target_height = int(face_width * 0.65)

    necklace = perspective_transform(
        jewellery,
        target_width,
        target_height,
        tilt=angle * 0.5
    )

    chin_x, chin_y = landmarks["chin"]

    x = chin_x - necklace.width // 2
    y = chin_y + int(face_width * 0.12)

    return overlay_image(
        person,
        necklace,
        x,
        y
    )


# ---------------- MAANG TIKKA ----------------

def apply_maang_tikka(person, jewellery, landmarks):
    face_width = calculate_face_width(landmarks)

    angle = calculate_face_angle(landmarks)

    target_width = int(face_width * 0.22)
    target_height = int(face_width * 0.48)

    tikka = resize_jewellery(
        jewellery,
        target_width,
        target_height
    )

    tikka = rotate_jewellery(tikka, angle)

    forehead = landmarks["forehead"]
    nose_bridge = landmarks["nose_bridge"]

    center_x = forehead[0]

    # Estimate placement between forehead and nose bridge.
    center_y = int(
        forehead[1] * 0.75
        + nose_bridge[1] * 0.25
    )

    x = center_x - tikka.width // 2
    y = center_y - tikka.height // 2

    return overlay_image(
        person,
        tikka,
        x,
        y
    )


# ---------------- MAIN PROCESSING ----------------

def generate_jewellery_preview(
    person_image,
    jewellery_image,
    category
):
    if category not in ALLOWED_CATEGORIES:
        raise ValueError("Invalid jewellery category.")

    landmarks = detect_face_landmarks(person_image)

    jewellery = remove_jewellery_background(
        jewellery_image
    )

    if category == "earrings":
        result = apply_earrings(
            person_image,
            jewellery,
            landmarks
        )

    elif category == "necklace":
        result = apply_necklace(
            person_image,
            jewellery,
            landmarks
        )

    elif category == "maang_tikka":
        result = apply_maang_tikka(
            person_image,
            jewellery,
            landmarks
        )

    return result.convert("RGB")


# ---------------- FLASK ROUTES ----------------

@app.route("/")
@app.route("/jewellery")
def jewellery_page():
    return render_template("Jewellery_try_on.html")


@app.route("/generated/<filename>")
def generated_image(filename):
    return app.send_static_file(
        "generated/" + filename
    )


@app.route("/api/jewellery-try-on", methods=["POST"])
def jewellery_try_on():
    try:
        person_file = request.files.get("person_photo")
        jewellery_file = request.files.get("jewellery_photo")

        category = request.form.get("category", "").lower()

        if not person_file or not jewellery_file:
            return jsonify({
                "success": False,
                "error": "Please upload both images."
            }), 400

        if category not in ALLOWED_CATEGORIES:
            return jsonify({
                "success": False,
                "error": "Invalid jewellery category."
            }), 400

        person_image = load_image(person_file)
        jewellery_image = load_image(jewellery_file)

        result = generate_jewellery_preview(
            person_image,
            jewellery_image,
            category
        )

        filename = f"{uuid.uuid4().hex}.jpg"
        output_path = OUTPUT_DIR / filename

        result.save(
            output_path,
            format="JPEG",
            quality=95,
            optimize=True
        )

        result_url = url_for(
            "generated_image",
            filename=filename,
            _external=True
        )

        return jsonify({
            "success": True,
            "result_url": result_url
        })

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:
        logger.exception("Jewellery try-on failed")

        return jsonify({
            "success": False,
            "error": "Something went wrong while processing the image."
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "error": "Uploaded images are too large."
    }), 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )


