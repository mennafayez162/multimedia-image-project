import cv2
import numpy as np
from PIL import Image


def read_bgr(img):
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def show(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def crop_image(img, box):
    left, top, right, bottom = box
    image = np.array(img.convert("RGB"))
    return Image.fromarray(image[top:bottom, left:right])


def grayscale_stages(img):
    bgr = read_bgr(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return [
        ("Original image", img.convert("RGB")),
        ("gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)", Image.fromarray(gray)),
    ]


def binary_stages(img):
    bgr = read_bgr(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    _, binary_100 = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
    return [
        ("Original image", img.convert("RGB")),
        ("gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)", Image.fromarray(gray)),
        ("_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)", Image.fromarray(binary)),
        ("Student task:  cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)", Image.fromarray(binary_100)),
    ]


def resize_image(img, width, height):
    bgr = read_bgr(img)
    resized = cv2.resize(bgr, (width, height))
    return show(resized)


def rotate_image(img, angle):
    bgr = read_bgr(img)
    codes = {
        "90 right": cv2.ROTATE_90_CLOCKWISE,
        "90 left": cv2.ROTATE_90_COUNTERCLOCKWISE,
        "180": cv2.ROTATE_180,
    }
    rotated = cv2.rotate(bgr, codes[angle])
    return show(rotated)