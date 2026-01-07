import cv2
import numpy as np

def process(img, k_size=5):
    kernel = np.ones((k_size, k_size), np.uint8)
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)