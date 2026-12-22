
import cv2
import mediapipe as mp
import csv
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
DATASET_DIR = BASE_DIR / "dataset"

WORDS = {
    "1": "Hello",
    "2": "Thank_You",
    "3": "Yes",
    "4": "No",
    "5": "Please"
}

BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision

options = Vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=Vision.RunningMode.VIDEO,
    num_hands=1
)

landmarker = Vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not camera.isOpened():
    print("Camera not opening!")
    exit()

print("Camera connected successfully!")
current_word = None
count = 0
start_time = time.time()

print("Press 1-5 to select a word.")
print("Press S to save a hand sample.")
print("Press Q to quit.")

try:
    while camera.isOpened():
        success, frame = camera.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]

            for point in landmarks:
                x = int(point.x * frame.shape[1])
                y = int(point.y * frame.shape[0])
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            cv2.putText(
                frame, "Hand Detected",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2
            )
        else:
            landmarks = None
            cv2.putText(
                frame, "Show your hand",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2
            )

        word_text = current_word if current_word else "Select word: 1-5"
        cv2.putText(
            frame, word_text,
            (20, 85), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (255, 255, 0), 2
        )
        cv2.putText(
            frame, f"Samples saved: {count}",
            (20, 125), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        cv2.imshow("Sign Language Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if chr(key) in WORDS:
            current_word = WORDS[chr(key)]
            count = 0
            print("Selected:", current_word)

        elif key == ord("s"):
            if current_word is None:
                print("Select a word first!")
            elif landmarks is None:
                print("No hand detected!")
            else:
                folder = DATASET_DIR / current_word
                folder.mkdir(parents=True, exist_ok=True)

                file_path = folder / "landmarks.csv"
                row = []

                for point in landmarks:
                    row.extend([point.x, point.y, point.z])

                with open(file_path, "a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(row)

                count += 1
                print(current_word, "sample saved:", count)

        elif key == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    landmarker.close()
