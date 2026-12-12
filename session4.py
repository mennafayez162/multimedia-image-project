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


def lab_resize_image(img):
    # مطابق لـ Lab 4, 5: resize(img, (rows//5, columns//6))
    gray = cv2.cvtColor(read_bgr(img), cv2.COLOR_BGR2GRAY)
    rows, columns = gray.shape

    image_resized = resize(gray, (rows // 5, columns // 6))
    image_resized = (image_resized * 255).astype(np.uint8)
    return Image.fromarray(image_resized)


def rescale_images(img):
    # مطابق لـ Lab 4, 5: rescale(img, factor)
    gray = cv2.cvtColor(read_bgr(img), cv2.COLOR_BGR2GRAY)
    results = []
    for factor in (0.25, 0.5, 0.75):
        image_rescaled = rescale(gray, factor)
        image_rescaled = (image_rescaled * 255).astype(np.uint8)
        results.append((f"rescale(img, {factor})", Image.fromarray(image_rescaled)))
    return results


def quantize_image(img, bits):
    # مطابق لـ Lab 4, 5 بالحرف: استخدام image.max() و np.digitize و np.vectorize
    image = np.array(img.convert("RGB"))
    bins = np.linspace(0, image.max(), 2**bits)
    image_digitization = np.digitize(image, bins)
    image_digitization = np.vectorize(bins.tolist().__getitem__)(image_digitization - 1).astype(np.uint8)
    return Image.fromarray(image_digitization)


def quantization_stages(img):
    results = [("Original image", img.convert("RGB"))]
    for bits in (5, 4, 3, 2):
        results.append((f"{bits} bit Quantization (2**{bits} levels)", quantize_image(img, bits)))
    return results


def rotate_image(img, angle):
    bgr = read_bgr(img)
    codes = {
        "90 right": cv2.ROTATE_90_CLOCKWISE,
        "90 left": cv2.ROTATE_90_COUNTERCLOCKWISE,
        "180": cv2.ROTATE_180,
    }
    rotated = cv2.rotate(bgr, codes[angle])
    return show(rotated)