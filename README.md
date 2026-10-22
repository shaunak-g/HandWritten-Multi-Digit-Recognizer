# Handwritten Multi-Digit Recognizer

A Python desktop application that recognizes handwritten numbers drawn on a canvas.

## Features

- Draw digits using a Tkinter interface
- Recognize multi-digit numbers using OpenCV contour detection
- Classify digits using an MLP neural network trained on MNIST
- Display per-digit confidence scores
- Save drawings as PNG images
- Clear the canvas and make new predictions

## Technologies

Python, Tkinter, OpenCV, NumPy, Pillow, Scikit-learn and MNIST.

## Project Structure

```text
ImageToBytes/
├── model/
│   └── digit_model.pkl
├── screenshots/
├── src/
│   ├── draw.py
│   ├── predictor.py
│   ├── segmentation.py
│   ├── train.py
│   └── utils.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

Python 3.10 or 3.11 is recommended.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

From the project root:

```bash
python src/draw.py
```

The application loads the trained model from `model/digit_model.pkl`.

## How It Works

1. Draw handwritten digits on the canvas.
2. OpenCV identifies separate digit contours.
3. Each digit is resized and centered into a 28 × 28 image.
4. The trained MLP predicts each digit.
5. The application displays the resulting number and confidence scores.

## Limitations

Touching digits and unusual handwriting may affect segmentation and prediction. Confidence scores are model estimates, not guarantees of correctness.

## Author

Shaunak Goswami
