import cv2
import numpy as np

def process(img, iterasi=1, k_size=5):
    kernel = np.ones((k_size, k_size), np.uint8)
    return cv2.erode(img, kernel, iterations=iterasi)