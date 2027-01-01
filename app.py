import streamlit as st
import numpy as np
import cv2

from streamlit_drawable_canvas import st_canvas
from src.predictor import predict_digit
from src.utils import prepare_digit


st.set_page_config(
    page_title="Handwritten Number Recognizer",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Handwritten Number Recognizer")
st.write("Draw a number or upload an image to recognise handwritten digits.")




def recognise_image(image):

    # Convert image to grayscale if needed
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Convert to binary image
    _, thresh = cv2.threshold(
        image, 127, 255, cv2.THRESH_BINARY
    )

    # Find external contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Sort digits from left to right
    contours = sorted(
        contours,
        key=lambda c: cv2.boundingRect(c)[0]
    )

    results = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        # Ignore very small components
        if w < 5 or h < 10:
            continue

        digit = thresh[y:y+h, x:x+w]

        arr = prepare_digit(digit)

        predicted, confidence, alternatives = predict_digit(arr)

        results.append({
            "digit": predicted,
            "confidence": confidence,
            "alternatives": alternatives
        })

    return results


def show_results(results):
    if not results:
        st.warning("No digits detected. Please try again.")
        return

    number = "".join(str(item["digit"]) for item in results)

    st.success(f"Predicted Number: {number}")

    st.subheader("Digit-wise Results")

    for i, item in enumerate(results, start=1):
        st.write(
            f"**Digit {i}: {item['digit']}** — "
            f"Confidence: {item['confidence']:.2f}%"
        )

        alternatives = ", ".join(
            f"{digit}: {confidence:.2f}%"
            for digit, confidence in item["alternatives"]
        )

        st.caption(f"Top predictions: {alternatives}")


tab1, tab2 = st.tabs(["Draw a Number", "Upload an Image"])


with tab1:
    st.subheader("Drawing Canvas")
    st.write("Draw white digits on the black canvas.")

    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1)",
        stroke_width=12,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        return_image_data=True,
        key="digit_canvas"
    )

    if st.button("Predict Drawing"):
        if canvas_result.image_data is None:
            st.warning("Please draw a number first.")
        else:
            drawing = canvas_result.image_data.astype(np.uint8)

            # Ignore transparent pixels and use the RGB image
            gray = cv2.cvtColor(
                drawing[:, :, :3],
                cv2.COLOR_RGB2GRAY
            )

            show_results(recognise_image(gray))


with tab2:
    st.subheader("Upload Handwritten Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:
        file_bytes = np.frombuffer(
            uploaded_file.read(),
            np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_GRAYSCALE
        )

        if image is not None:
            st.image(image, caption="Uploaded Image")

            if st.button("Predict Uploaded Image"):
                show_results(recognise_image(image))
        else:
            st.error("Could not read this image. Please upload another.")