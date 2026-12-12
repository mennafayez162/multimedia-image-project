import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def figure_to_image(fig):
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return image


def rgb_histogram_stages(img):
    image = np.array(img.convert("RGB"))

    fig = plt.figure(figsize=(8, 4))
    for i, col in enumerate(('r', 'g', 'b')):
        h = cv2.calcHist([image], [i], None, [256], [0, 256])
        plt.plot(h, color=col)
    plt.title('calcHist (color)')
    stages = [("calcHist for the R, G, B channels, plotted together", figure_to_image(fig))]

    for i, color in enumerate(('red', 'green', 'blue')):
        hist = cv2.calcHist([image], [i], None, [256], [0, 256])
        fig = plt.figure(figsize=(8, 4))
        plt.bar(range(256), hist.flatten(), color=color)
        plt.title(color.capitalize() + " channel")
        stages.append((f"{color.capitalize()} channel:  plt.bar(range(256), hist.flatten(), color = '{color}')",
                       figure_to_image(fig)))
    return stages
