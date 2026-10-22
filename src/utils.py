
import cv2
import numpy as np


def prepare_digit(digit):
    """Convert a cropped digit into a centred 28x28 MNIST-style image."""

    # Ensure a binary, white-on-black image.
    digit = np.where(digit > 0, 255, 0).astype(np.uint8)

    if digit.size == 0 or not np.any(digit):
        return np.zeros((1, 784), dtype=np.float32)

    # Find the digit's bounding box and remove surrounding black space.
    coords = cv2.findNonZero(digit)
    x, y, w, h = cv2.boundingRect(coords)
    digit = digit[y:y+h, x:x+w]

    # Resize while preserving the aspect ratio.
    scale = 20.0 / max(h, w)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    digit = cv2.resize(
        digit,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )

    # Place the digit in a 28x28 canvas.
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = digit

    # Centre using the image's centre of mass.
    moments = cv2.moments(canvas)

    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        shift_x = int(round(13.5 - cx))
        shift_y = int(round(13.5 - cy))

        matrix = np.float32([
            [1, 0, shift_x],
            [0, 1, shift_y]
        ])

        canvas = cv2.warpAffine(
            canvas,
            matrix,
            (28, 28),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    # Return the shape expected by the trained MLP.
    return (canvas.astype(np.float32) / 255.0).reshape(1, 784)
