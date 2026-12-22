
import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

camera = None
running = False

def start_camera():
    global camera, running

    if running:
        return

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        status_label.config(text="Camera not opening!")
        return

    running = True
    status_label.config(text="Camera Started")
    show_frame()

def show_frame():
    global camera, running

    if not running or camera is None:
        return

    success, frame = camera.read()

    if success:
        frame = cv2.flip(frame, 1)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        img = Image.fromarray(frame)
        img = img.resize((500, 350))
        photo = ImageTk.PhotoImage(img)

        camera_label.config(image=photo)
        camera_label.image = photo

    root.after(10, show_frame)

def stop_camera():
    global camera, running

    running = False

    if camera is not None:
        camera.release()
        camera = None

    camera_label.config(image="")
    camera_label.image = None
    status_label.config(text="Camera Stopped")

def close_app():
    stop_camera()
    root.destroy()

root = tk.Tk()
root.title("Sign Language Detection")
root.geometry("750x650")
root.configure(bg="#eaf2f8")

title = tk.Label(
    root,
    text="SIGN LANGUAGE DETECTION",
    font=("Arial", 22, "bold"),
    bg="#eaf2f8"
)
title.pack(pady=15)

camera_label = tk.Label(root, bg="black")
camera_label.pack(pady=10)

button_frame = tk.Frame(root, bg="#eaf2f8")
button_frame.pack(pady=10)

start_button = tk.Button(
    button_frame,
    text="Start Camera",
    command=start_camera,
    font=("Arial", 12, "bold"),
    bg="#2ecc71",
    width=15
)
start_button.grid(row=0, column=0, padx=10)

stop_button = tk.Button(
    button_frame,
    text="Stop Camera",
    command=stop_camera,
    font=("Arial", 12, "bold"),
    bg="#e74c3c",
    fg="white",
    width=15
)
stop_button.grid(row=0, column=1, padx=10)

status_label = tk.Label(
    root,
    text="Camera Not Started",
    font=("Arial", 12),
    bg="#eaf2f8"
)
status_label.pack(pady=10)

words_label = tk.Label(
    root,
    text="Available Signs: Hello | Thank You | Yes | No | Please",
    font=("Arial", 11, "bold"),
    bg="#eaf2f8"
)
words_label.pack(pady=10)

root.protocol("WM_DELETE_WINDOW", close_app)
root.mainloop()
