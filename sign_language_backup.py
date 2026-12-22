import cv2
import mediapipe as mp
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from datetime import datetime
from pathlib import Path

root = tk.Tk()
root.title("Sign Language Detection")
root.geometry("950x750")
root.configure(bg="#202a44")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=RunningMode.IMAGE,
    num_hands=2
)

landmarker = HandLandmarker.create_from_options(options)

camera = None
camera_running = False

def allowed_time():
    now = datetime.now()
    return 18 <= now.hour < 22

def detect_hand(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect(mp_image)

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            for point in hand:
                h, w, _ = image.shape
                x = int(point.x * w)
                y = int(point.y * h)
                cv2.circle(image, (x, y), 5, (0, 255, 0), -1)

        return image, "Hand Detected"

    return image, "No Hand Detected"

def upload_image():
    if not allowed_time():
        result_label.config(text="Available only from 6 PM to 10 PM")
        return

    path = filedialog.askopenfilename(
        filetypes=[("Images", "*.jpg *.jpeg *.png")]
    )

    if not path:
        return

    image = cv2.imread(path)

    if image is None:
        result_label.config(text="Unable to open image")
        return

    image, message = detect_hand(image)
    show_image(image)
    result_label.config(text=message)

def show_image(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image)
    image.thumbnail((700, 430))

    photo = ImageTk.PhotoImage(image)
    image_label.config(image=photo)
    image_label.image = photo

def start_camera():
    global camera, camera_running

    if not allowed_time():
        result_label.config(text="Available only from 6 PM to 10 PM")
        return

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        result_label.config(text="Camera not available")
        return

    camera_running = True
    camera_loop()

def camera_loop():
    global camera, camera_running

    if not camera_running or camera is None:
        return

    success, frame = camera.read()

    if success:
        frame, message = detect_hand(frame)
        cv2.putText(
            frame, message, (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1,
            (0, 255, 0), 2
        )
        show_image(frame)
        result_label.config(text=message)

    root.after(30, camera_loop)

def stop_camera():
    global camera, camera_running

    camera_running = False

    if camera is not None:
        camera.release()
        camera = None

    result_label.config(text="Camera stopped")

def close_app():
    stop_camera()
    landmarker.close()
    root.destroy()

title = tk.Label(
    root,
    text="SIGN LANGUAGE DETECTION",
    font=("Arial", 24, "bold"),
    bg="#202a44",
    fg="white"
)
title.pack(pady=20)

tk.Label(
    root,
    text="Hand Gesture Recognition System",
    font=("Arial", 14),
    bg="#202a44",
    fg="white"
).pack(pady=5)

tk.Button(
    root, text="Upload Image",
    command=upload_image,
    font=("Arial", 13, "bold"),
    bg="#00a8cc", fg="white",
    width=22
).pack(pady=10)

tk.Button(
    root, text="Start Real-Time Camera",
    command=start_camera,
    font=("Arial", 13, "bold"),
    bg="#168aad", fg="white",
    width=22
).pack(pady=10)

tk.Button(
    root, text="Stop Camera",
    command=stop_camera,
    font=("Arial", 13, "bold"),
    bg="#d62828", fg="white",
    width=22
).pack(pady=10)

image_label = tk.Label(root, bg="#202a44")
image_label.pack(pady=15)

result_label = tk.Label(
    root,
    text="Available from 6 PM to 10 PM",
    font=("Arial", 14),
    bg="#202a44",
    fg="white"
)
result_label.pack(pady=10)

root.protocol("WM_DELETE_WINDOW", close_app)
root.mainloop()