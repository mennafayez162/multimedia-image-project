import cv2
import numpy as np
from PIL import Image


def cmy_array(rgb):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    image = image / 255

    B, G, R = cv2.split(image)

    C = 1 - R
    M = 1 - G
    Y = 1 - B

    cmy_image = cv2.merge([C, M, Y])
    return (cmy_image * 255).astype(np.uint8)
    


def cmyk_array(rgb):
    rgb_image = rgb / 255.0

    r, g, b = cv2.split(rgb_image)

    k = 1 - np.maximum(np.maximum(r, g), b)

    c = (1 - r - k) / (1 - k + 1e-10)
    m = (1 - g - k) / (1 - k + 1e-10)
    y = (1 - b - k) / (1 - k + 1e-10)

    cmyk_image = cv2.merge([c, m, y, k])
    return (cmyk_image * 255).astype(np.uint8)


def to_cmy(img):
    return Image.fromarray(cmy_array(np.array(img.convert("RGB"))))


def to_hsv(img):
    image = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return Image.fromarray(image)


def cmyk_stages(img):
    rgb = np.array(img.convert("RGB"))
    cmyk = cmyk_array(rgb)

    k = cmyk[..., 3]
    alpha = (k / 255.0)[..., None]
    shown = cmyk[..., :3] * alpha + 255.0 * (1.0 - alpha)

    return [
        ("Original", img.convert("RGB")),
        ("CMY:  C = 1 - R,  M = 1 - G,  Y = 1 - B", Image.fromarray(cmy_array(rgb))),
        (
            "CMYK:  k = 1 - max(r, g, b),  c = (1 - r - k) / (1 - k + 1e-10), same for m and y   "
            "(imshow shows the 4 channels as RGBA: K is transparency)",
            Image.fromarray(np.round(shown).astype(np.uint8)),
        ),
        ("K (Black):  plt.imshow(k, cmap='gray_r')", Image.fromarray(255 - k)),
    ]