import sys

import cv2
import numpy as np


def phone_photo(img_bgr: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    angle = rng.uniform(-8, 8) * strength
    R = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    dst = src @ R[:, :2].T + R[:, 2]
    max_shift = 0.03 * w * strength
    dst = dst + rng.uniform(-max_shift, max_shift, size=(4, 2))
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    grey = int(rng.integers(0, 256))
    img = cv2.warpPerspective(img_bgr, M, (w, h),
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(grey, grey, grey))
    img = img.astype(np.float32)

    # 2. colour and brightness
    brightness = 1 + rng.uniform(-0.2, 0.2) * strength
    tint = 1 + rng.uniform(-0.1, 0.1, size=3) * strength      # one value each for B, G, R
    img = img * (brightness * tint).astype(np.float32)

    # 3. glare: a soft white spot
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    radius = rng.uniform(0.15, 0.40) * w
    alpha = min(rng.uniform(0.2, 0.6) * strength, 1.0)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
    mask = np.exp(-dist2 / (2 * radius ** 2))[..., None]      # (h, w, 1)
    img = img * (1 - alpha * mask) + 255 * alpha * mask

    # 4. blur
    sigma = rng.uniform(0, 0.004) * w * strength
    if sigma > 0.1:
        img = cv2.GaussianBlur(img, (0, 0), sigma)            # (0, 0): kernel size chosen from sigma

    # 5. save like a phone
    img = np.clip(img, 0, 255).astype(np.uint8)
    quality = int(rng.integers(50, 91))                       # 91 is excluded, so 50 to 90
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


if __name__ == "__main__":
    card = cv2.imread(sys.argv[1])
    if card is None:
        sys.exit(f"Could not read {sys.argv[1]}")
    copies = [phone_photo(card, np.random.default_rng(seed)) for seed in range(8)]
    cv2.imwrite("distort_check.png", np.hstack(copies))
    print("saved distort_check.png")
