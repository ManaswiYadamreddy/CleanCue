"""Face crop for arbitrary photos and paste-back of the restored face.

The crop is the one used for our own photos (hqprompt/class_faces.py: FFHQ quad from 68 FAN landmarks), so a
photo is cropped exactly like the faces the model was evaluated on. `paste_back` inverts that crop: the quad is a
rotated square, so square -> photo is an affine map.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps

from hqprompt.class_faces import DETECT_MAX_SIDE, crop_quad, ffhq_quad, largest_face

FACE_SIZE = 512
FEATHER = 24          # px (in the 512 face) over which the pasted face fades into the photo


class NoFaceError(RuntimeError):
    pass


def align(img: Image.Image, detect, size: int = FACE_SIZE) -> tuple[Image.Image, np.ndarray, Image.Image]:
    """-> (face crop size x size, quad (4,2) in photo pixels, the upright RGB photo the quad refers to).
    detect(uint8 HxWx3) -> list of (68,2) landmark arrays or None. Same steps as class_faces.align_image."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = min(1.0, DETECT_MAX_SIDE / max(img.size))
    small = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS) if s < 1 else img
    lm = largest_face(detect(np.asarray(small)))
    if lm is None:
        raise NoFaceError("no face found in the photo")
    quad = ffhq_quad(lm / s)
    return crop_quad(img, quad, size), quad, img


def square_to_photo(quad: np.ndarray, size: int = FACE_SIZE) -> np.ndarray:
    """2x3 affine matrix: pixel index (u, v) in the size x size face -> pixel index in the photo.

    crop_quad samples the photo with PIL's QUAD transform at continuous coordinates quad + 0.5, i.e. output corner
    (0,0) -> quad[0] (TL), (0,H) -> quad[1] (BL), (W,H) -> quad[2] (BR), (W,0) -> quad[3] (TR)."""
    q = np.asarray(quad, dtype=np.float64)
    e_u = (q[3] - q[0]) / size          # one face pixel along u (to the right)
    e_v = (q[1] - q[0]) / size          # one face pixel along v (down)
    origin = q[0] + 0.5 * (e_u + e_v)   # centre of face pixel (0, 0), in photo pixel-index coordinates
    return np.array([[e_u[0], e_v[0], origin[0]], [e_u[1], e_v[1], origin[1]]], dtype=np.float64)


def paste_back(photo: Image.Image, face: Image.Image, quad: np.ndarray) -> Image.Image:
    """Warp the restored face back into the photo with a feathered edge. photo: the upright RGB photo from align."""
    size = face.size[0]
    m = square_to_photo(quad, size)
    w, h = photo.size
    warped = cv2.warpAffine(np.asarray(face.convert("RGB")), m, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = np.zeros((size, size), np.float32)
    mask[FEATHER:-FEATHER, FEATHER:-FEATHER] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=FEATHER / 2)
    alpha = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    alpha = alpha[..., None]
    out = alpha * warped.astype(np.float32) + (1 - alpha) * np.asarray(photo, dtype=np.float32)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
