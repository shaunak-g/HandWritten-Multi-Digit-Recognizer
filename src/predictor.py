
import joblib
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "digit_model.pkl"

model = joblib.load(MODEL_PATH)


def predict_digit(arr):
    probabilities = model.predict_proba(arr)[0]

    top_indices = np.argsort(probabilities)[-3:][::-1]

    predicted_digit = int(top_indices[0])
    confidence = float(probabilities[predicted_digit] * 100)

    alternatives = [
        (int(digit), float(probabilities[digit] * 100))
        for digit in top_indices
    ]

    return predicted_digit, confidence, alternatives
