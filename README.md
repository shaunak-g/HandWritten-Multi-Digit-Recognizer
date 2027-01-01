# Handwritten Multi-Digit Recognizer

A machine-learning application that recognizes handwritten multi-digit numbers from a drawing canvas or an uploaded image. The project uses OpenCV for image processing and digit segmentation, and an MLP classifier trained on MNIST to predict each digit.

## Live Demo

**Try the app:** [Handwritten Multi-Digit Recognizer](https://handwritten-multi-digit-recognizer-epbddhmmtwwxvjxvpqubff.streamlit.app/)

## Features

- Draw handwritten digits directly in the Streamlit app.
- Upload an image containing handwritten numbers.
- Detect and segment individual digits using OpenCV contour detection.
- Classify each digit using an MLP neural network trained on MNIST.
- Display the recognized multi-digit number.
- Preprocess input images to match the MNIST model's 28 × 28 format.

## Technologies

- Python
- Streamlit
- streamlit-drawable-canvas
- OpenCV
- NumPy
- Pillow
- scikit-learn
- MNIST
- joblib

## Project Structure

```text
HandWritten-Multi-Digit-Recognizer/
├── app.py
├── model/
│   └── digit_model.pkl
├── src/
│   ├── draw.py
│   ├── predictor.py
│   ├── segmentation.py
│   ├── train.py
│   └── utils.py
├── README.md
└── requirements.txt
```

## Run Locally

Python 3.10 or 3.11 is recommended.

1. Clone the repository:

   ```bash
   git clone https://github.com/shaunak-g/HandWritten-Multi-Digit-Recognizer.git
   cd HandWritten-Multi-Digit-Recognizer
   ```

2. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Start the Streamlit app:

   ```bash
   streamlit run app.py
   ```

4. Open the local URL displayed in your terminal (usually `http://localhost:8501`).

## How It Works

1. The user draws digits or uploads an image.
2. The input image is converted into a suitable binary representation.
3. OpenCV detects digit contours and orders them from left to right.
4. Each digit is cropped, resized while preserving its aspect ratio, placed on a 28 × 28 canvas, and centered.
5. The preprocessed digit is passed to the trained MLP classifier.
6. The predicted digits are combined to form the recognized number.

## Model

The classifier is an `MLPClassifier` from scikit-learn, trained on the MNIST handwritten digit dataset. The trained model is stored in `model/digit_model.pkl` and loaded for inference.

## Limitations

- Touching or overlapping digits can make segmentation difficult.
- Unusual handwriting, image quality, and inconsistent spacing may affect predictions.
- Predictions are model estimates and are not guaranteed to be correct.

## Author

Shaunak Goswami
