"""
Preprocessor: konversi frame BGR menjadi gambar biner siap-deteksi.

Pipeline (sesuai prototipe main.py):
    grayscale -> Gaussian blur -> threshold inversi -> median blur -> dilasi
"""

from __future__ import annotations

import cv2
import numpy as np


def preprocess(
    frame: np.ndarray,
    blur_ksize: int = 5,
    threshold_value: int = 150,
    median_ksize: int = 5,
    dilate_iter: int = 1,
) -> np.ndarray:
    """
    Ubah frame BGR menjadi gambar biner (uint8) untuk deteksi rasio piksel.

    Args:
        frame: input BGR (H, W, 3).
        blur_ksize: kernel Gaussian blur (ganjil).
        threshold_value: nilai cutoff untuk THRESH_BINARY_INV.
        median_ksize: kernel median blur (ganjil).
        dilate_iter: jumlah iterasi dilasi.

    Returns:
        np.ndarray uint8 (H, W) bernilai 0 atau 255.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Frame kosong / None")

    if frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 1)

    _, thresh = cv2.threshold(
        blur,
        threshold_value,
        255,
        cv2.THRESH_BINARY_INV,
    )

    median = cv2.medianBlur(thresh, median_ksize)

    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(median, kernel, iterations=dilate_iter)

    return dilated
