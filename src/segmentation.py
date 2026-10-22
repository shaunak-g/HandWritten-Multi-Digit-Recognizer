import cv2
import numpy as np


def segment_digits(img):

    # Threshold image
    _, thresh = cv2.threshold(
        img,
        20,
        255,
        cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Sort left → right
    contours = sorted(
        contours,
        key=lambda c: cv2.boundingRect(c)[0]
    )

    digits = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        # Ignore tiny dots/noise
        if w < 5 or h < 5:
            continue

        digit = thresh[y:y+h, x:x+w]

        digits.append(digit)

    return digits