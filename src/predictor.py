
import joblib
import numpy as np

model = joblib.load("../model/digit_model.pkl")


def predict_digit(arr):
    """Return the predicted digit, confidence, and top three guesses."""

    probabilities = model.predict_proba(arr)[0]

    top_indices = np.argsort(probabilities)[-3:][::-1]

    predicted_digit = int(top_indices[0])
    confidence = float(probabilities[predicted_digit] * 100)

    alternatives = [
        (int(digit), float(probabilities[digit] * 100))
        for digit in top_indices
    ]

    return predicted_digit, confidence, alternatives
