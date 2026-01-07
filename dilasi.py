import cv2
import numpy as np

def process(img, iterasi=1, k_size=5):
    # Menggunakan k_size dari input aplikasi
    kernel = np.ones((k_size, k_size), np.uint8)
    return cv2.dilate(img, kernel, iterations=iterasi)