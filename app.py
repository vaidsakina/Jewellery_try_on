
import uuid
from io import BytesIO
from pathlib import Path

import mediapipe as mp
import numpy as np

from flask import (
    Flask,
    jsonify,
    request,
    send_from_directory,
    render_template
)

from PIL import Image, ImageOps
from rembg import remove, new_session


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

TEMPLATE_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

GENERATED_DIR = BASE_DIR / "generated"
GENERATED_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR),
    static_folder=str(STATIC_DIR)
)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


# ==========================================================
# 2. LOAD AI MODELS
# ==========================================================

print("Loading MediaPipe Face Mesh...")

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

print("MediaPipe loaded successfully.")

rembg_session = None


def get_rembg_session():

    global rembg_session

    if rembg_session is None:

        print("Loading U2Net background removal model...")

        rembg_session = new_session("u2net")

        print("U2Net loaded successfully.")

    return rembg_session


# ==========================================================
# 3. FILE VALIDATION
# ==========================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def load_uploaded_image(file):

    if not file or not file.filename:
        raise ValueError("Please upload both images.")

    if not allowed_file(file.filename):
        raise ValueError(
            "Only JPG, JPEG, PNG and WEBP images are supported."
        )

    image_bytes = file.read()

    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    if len(image_bytes) > MAX_FILE_SIZE:
        raise ValueError(
            "Each image must be smaller than 10 MB."
        )

    try:

        image = Image.open(BytesIO(image_bytes))
        image.load()

        # Correct mobile photo orientation.
        image = ImageOps.exif_transpose(image)

        return image.convert("RGB")

    except Exception:

        raise ValueError(
            "The uploaded file is not a valid image."
        )


# ==========================================================
# 4. REMOVE JEWELLERY BACKGROUND
# ==========================================================

def remove_jewellery_background(jewellery_image):

    image_buffer = BytesIO()

    jewellery_image.save(
        image_buffer,
        format="PNG"
    )

    image_bytes = image_buffer.getvalue()

    session = get_rembg_session()

    transparent_bytes = remove(
        image_bytes,
        session=session
    )

    transparent_image = Image.open(
        BytesIO(transparent_bytes)
    ).convert("RGBA")

    # Remove excessive transparent margins.
    bbox = transparent_image.getbbox()

    if bbox:
        transparent_image = transparent_image.crop(bbox)

    return transparent_image


# ==========================================================
# 5. FACE LANDMARK DETECTION
# ==========================================================

def detect_face_landmarks(person_image):

    rgb_image = np.array(
        person_image.convert("RGB")
    )

    results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:

        raise ValueError(
            "No face detected. Please upload a clear, "
            "front-facing photograph."
        )

    height, width, _ = rgb_image.shape

    landmarks = results.multi_face_landmarks[0].landmark

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    return points


# ==========================================================
# 6. IMAGE OVERLAY HELPERS
# ==========================================================

def resize_jewellery(jewellery, target_width):

    target_width = max(1, int(target_width))

    scale = target_width / jewellery.width

    target_height = max(
        1,
        int(jewellery.height * scale)
    )

    return jewellery.resize(
        (target_width, target_height),
        Image.Resampling.LANCZOS
    )


def overlay_image(background, overlay, center_x, top_y):

    overlay = overlay.convert("RGBA")

    background = background.convert("RGBA")

    x = int(center_x - overlay.width / 2)
    y = int(top_y)

    # Handle overlays that extend beyond the photograph.
    background.alpha_composite(
        overlay,
        (x, y)
    )

    return background


# ==========================================================
# 7. NECKLACE PLACEMENT
# ==========================================================

def apply_necklace(person_image, jewellery, landmarks):

    left_face = landmarks[234]
    right_face = landmarks[454]
    chin = landmarks[152]

    face_width = abs(
        right_face[0] - left_face[0]
    )

    face_height = abs(
        landmarks[10][1] - chin[1]
    )

    center_x = (
        left_face[0] + right_face[0]
    ) / 2

    target_width = face_width * 1.45

    resized = resize_jewellery(
        jewellery,
        target_width
    )

    top_y = chin[1] + face_height * 0.18

    return overlay_image(
        person_image,
        resized,
        center_x,
        top_y
    )


# ==========================================================
# 8. EARRINGS PLACEMENT
# ==========================================================

def apply_earrings(person_image, jewellery, landmarks):

    left_face = landmarks[234]
    right_face = landmarks[454]

    face_width = abs(
        right_face[0] - left_face[0]
    )

    target_width = face_width * 0.28

    resized = resize_jewellery(
        jewellery,
        target_width
    )

    left_earring = resized.copy()

    right_earring = resized.copy()

    right_earring = right_earring.transpose(
        Image.Transpose.FLIP_LEFT_RIGHT
    )

    left_x = (
        left_face[0] - target_width * 0.35
    )

    right_x = (
        right_face[0] + target_width * 0.35
    )

    left_top = left_face[1]
    right_top = right_face[1]

    result = overlay_image(
        person_image,
        left_earring,
        left_x,
        left_top
    )

    result = overlay_image(
        result,
        right_earring,
        right_x,
        right_top
    )

    return result


# ==========================================================
# 9. MAANG TIKKA PLACEMENT
# ==========================================================

def apply_maang_tikka(person_image, jewellery, landmarks):

    left_face = landmarks[234]
    right_face = landmarks[454]

    forehead_top = landmarks[10]
    nose_bridge = landmarks[168]

    face_width = abs(
        right_face[0] - left_face[0]
    )

    center_x = (
        left_face[0] + right_face[0]
    ) / 2

    target_width = face_width * 0.42

    resized = resize_jewellery(
        jewellery,
        target_width
    )

    top_y = int(
        (forehead_top[1] + nose_bridge[1]) / 2
        - resized.height * 0.25
    )

    return overlay_image(
        person_image,
        resized,
        center_x,
        top_y
    )


# ==========================================================
# 10. CATEGORY PROCESSING
# ==========================================================

def generate_jewellery_preview(
    person_image,
    jewellery_image,
    category
):

    supported_categories = {
        "necklace",
        "earrings",
        "maang_tikka"
    }

    if category not in supported_categories:

        raise ValueError(
            "Please select necklace, earrings or maang tikka."
        )

    landmarks = detect_face_landmarks(person_image)

    jewellery = remove_jewellery_background(
        jewellery_image
    )

    if category == "necklace":

        result = apply_necklace(
            person_image,
            jewellery,
            landmarks
        )

    elif category == "earrings":

        result = apply_earrings(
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


# ==========================================================
# 11. SERVE HTML
# ==========================================================

@app.route("/")
@app.route("/jewellery")
def home():

    return render_template(
        "Jewellery_try_on.html"
    )


# ==========================================================
# 12. GENERATED IMAGE ROUTE
# ==========================================================

@app.route("/generated/<filename>")
def generated_image(filename):

    return send_from_directory(
        GENERATED_DIR,
        filename,
        as_attachment=False
    )


# ==========================================================
# 13. JEWELLERY TRY-ON API
# ==========================================================

@app.route(
    "/api/jewellery-try-on",
    methods=["POST"]
)
def jewellery_try_on():

    try:

        person_file = request.files.get(
            "person_photo"
        )

        jewellery_file = request.files.get(
            "jewellery_photo"
        )

        category = request.form.get(
            "category",
            ""
        ).strip().lower()

        if not person_file or not jewellery_file:

            return jsonify({
                "success": False,
                "error": "Please upload both photographs."
            }), 400

        if not category:

            return jsonify({
                "success": False,
                "error": "Please select a jewellery category."
            }), 400

        person_image = load_uploaded_image(
            person_file
        )

        jewellery_image = load_uploaded_image(
            jewellery_file
        )

        result = generate_jewellery_preview(
            person_image,
            jewellery_image,
            category
        )

        # Generate a unique output filename.
        filename = f"{uuid.uuid4().hex}.png"

        output_path = GENERATED_DIR / filename

        result.save(
            output_path,
            format="PNG",
            optimize=True
        )

        result_url = f"/generated/{filename}"

        return jsonify({

            "success": True,

            "result_url": result_url,

            "message": "Jewellery preview generated successfully."

        }), 200

    except ValueError as error:

        return jsonify({

            "success": False,

            "error": str(error)

        }), 400

    except Exception:

        app.logger.exception(
            "Jewellery try-on processing failed"
        )

        return jsonify({

            "success": False,

            "error": (
                "Something went wrong while creating "
                "your jewellery preview. Please try again."
            )

        }), 500


# ==========================================================
# 14. FILE SIZE ERROR
# ==========================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "success": False,

        "error": (
            "Uploaded files are too large. "
            "Please keep each image below 10 MB."
        )

    }), 413


# ==========================================================
# 15. RUN APPLICATION
# ==========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
