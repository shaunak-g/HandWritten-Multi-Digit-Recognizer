
import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageDraw
import numpy as np
import cv2

from predictor import predict_digit
from utils import prepare_digit


WIDTH = 280
HEIGHT = 280
BRUSH_WIDTH = 8

BG = "#F4F6FA"
TEXT = "#1F2937"
BLUE = "#2563EB"
GREEN = "#16A34A"
RED = "#DC2626"


window = tk.Tk()
window.title("Handwritten Number Recognizer")
window.geometry("760x780")
window.resizable(False, False)
window.configure(bg=BG)

title = tk.Label(
    window,
    text="Handwritten Number Recognizer",
    font=("Segoe UI", 23, "bold"),
    bg=BG,
    fg=TEXT
)
title.pack(pady=(18, 4))

subtitle = tk.Label(
    window,
    text="Draw a number below, then click Predict",
    font=("Segoe UI", 11),
    bg=BG,
    fg="#64748B"
)
subtitle.pack(pady=(0, 14))


# Drawing canvas
canvas_frame = tk.Frame(window, bg="white", padx=3, pady=3)
canvas_frame.pack()

canvas = tk.Canvas(
    canvas_frame,
    width=WIDTH,
    height=HEIGHT,
    bg="black",
    highlightthickness=0,
    cursor="crosshair"
)
canvas.pack()

image = Image.new("L", (WIDTH, HEIGHT), 0)
draw = ImageDraw.Draw(image)
last_point = None


def start_draw(event):
    global last_point

    last_point = (event.x, event.y)
    r = BRUSH_WIDTH // 2

    canvas.create_oval(
        event.x-r, event.y-r,
        event.x+r, event.y+r,
        fill="white", outline="white"
    )

    draw.ellipse(
        (event.x-r, event.y-r, event.x+r, event.y+r),
        fill=255
    )


def paint(event):
    global last_point

    if last_point is None:
        start_draw(event)
        return

    x1, y1 = last_point
    x2, y2 = event.x, event.y

    canvas.create_line(
        x1, y1, x2, y2,
        fill="white",
        width=BRUSH_WIDTH,
        capstyle=tk.ROUND,
        joinstyle=tk.ROUND,
        smooth=True
    )

    draw.line(
        (x1, y1, x2, y2),
        fill=255,
        width=BRUSH_WIDTH
    )

    r = BRUSH_WIDTH // 2
    draw.ellipse(
        (x2-r, y2-r, x2+r, y2+r),
        fill=255
    )

    last_point = (x2, y2)


def stop_draw(event):
    global last_point
    last_point = None


canvas.bind("<Button-1>", start_draw)
canvas.bind("<B1-Motion>", paint)
canvas.bind("<ButtonRelease-1>", stop_draw)


# Results panel
result_frame = tk.Frame(
    window,
    bg="white",
    padx=18,
    pady=12,
    highlightbackground="#E2E8F0",
    highlightthickness=1
)
result_frame.pack(padx=25, pady=(18, 10), fill="x")

tk.Label(
    result_frame,
    text="PREDICTION",
    font=("Segoe UI", 10, "bold"),
    bg="white",
    fg="#64748B"
).pack()

prediction_label = tk.Label(
    result_frame,
    text="—",
    font=("Segoe UI", 30, "bold"),
    bg="white",
    fg=BLUE
)
prediction_label.pack(pady=(3, 8))

details_label = tk.Label(
    result_frame,
    text="Your digit-by-digit results will appear here.",
    font=("Consolas", 11),
    bg="white",
    fg=TEXT,
    justify="left",
    anchor="w"
)
details_label.pack(fill="x")


def predict():
    img = np.array(image)

    if not np.any(img):
        prediction_label.config(text="—", fg=BLUE)
        details_label.config(text="Draw a number first!")
        return

    _, thresh = cv2.threshold(img, 20, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=lambda c: cv2.boundingRect(c)[0]
    )

    results = []

git statu
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        print(f"Contour: x={x}, y={y}, w={w}, h={h}")

        if w < 4 or h < 12 or cv2.contourArea(contour) < 10:
            continue

        digit = thresh[y:y+h, x:x+w]
        arr = prepare_digit(digit)
        preview = (arr.reshape(28, 28) * 255).astype(np.uint8)

        predicted_digit, confidence, alternatives = predict_digit(arr)

        print(
            f"Predicted: {predicted_digit}, "
            f"confidence: {confidence:.2f}%, "
            f"top 3: {alternatives}"
        )

        results.append({
            "digit": str(predicted_digit),
            "confidence": confidence
        })

    if not results:
        prediction_label.config(text="—", fg=BLUE)
        details_label.config(
            text="No digits detected.\nTry drawing a little larger."
        )
        return

    number = "".join(item["digit"] for item in results)

    prediction_label.config(text=number, fg=GREEN)

    lines = [
        f"Position {i}: {item['digit']}  |  "
        f"Confidence: {item['confidence']:.2f}%"
        for i, item in enumerate(results, start=1)
    ]

    details_label.config(text="\n".join(lines))


def clear():
    global image, draw, last_point

    canvas.delete("all")
    image = Image.new("L", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(image)
    last_point = None

    prediction_label.config(text="—", fg=BLUE)
    details_label.config(
        text="Your digit-by-digit results will appear here."
    )


def save_image():
    file_path = filedialog.asksaveasfilename(
        title="Save your drawing",
        defaultextension=".png",
        filetypes=[("PNG image", "*.png")]
    )

    if not file_path:
        return

    try:
        image.save(file_path)
        messagebox.showinfo(
            "Image Saved",
            f"Drawing saved successfully:\n{file_path}"
        )
    except OSError as exc:
        messagebox.showerror("Save Failed", str(exc))


# Buttons
button_frame = tk.Frame(window, bg=BG)
button_frame.pack(pady=(4, 12))


def make_button(parent, text, command, color):
    return tk.Button(
        parent,
        text=text,
        command=command,
        width=13,
        height=2,
        bg=color,
        fg="white",
        activebackground=color,
        activeforeground="white",
        font=("Segoe UI", 11, "bold"),
        relief="flat",
        cursor="hand2",
        bd=0
    )


make_button(
    button_frame, "Save Drawing", save_image, GREEN
).pack(side=tk.LEFT, padx=6)

make_button(
    button_frame, "Predict", predict, BLUE
).pack(side=tk.LEFT, padx=6)

make_button(
    button_frame, "Clear", clear, RED
).pack(side=tk.LEFT, padx=6)

tk.Label(
    window,
    text="Python  •  OpenCV  •  Scikit-learn  •  MNIST",
    font=("Segoe UI", 9),
    bg=BG,
    fg="#64748B"
).pack(pady=(0, 12))

window.mainloop()
