import numpy as np
from PIL import Image


def quantize_stages(img):
    image = np.array(img.convert("RGB"))

    stages = [("Original image", img.convert("RGB"))]
    for bits in (5, 4, 3, 2):
        bins = np.linspace(0, image.max(), 2 ** bits)
        image_digitization = np.digitize(image, bins)
        image_digitization = bins[image_digitization - 1].astype(int)
        stages.append((f"{bits} bit Quantization:  2 ** {bits} = {2 ** bits} levels",
                       Image.fromarray(image_digitization.astype(np.uint8))))
    return stages
