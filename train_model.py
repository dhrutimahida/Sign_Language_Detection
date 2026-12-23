
import cv2
import numpy as np
import joblib
from pathlib import Path

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Project folder
BASE_DIR = Path(__file__).parent

# Dataset folder
DATASET_DIR = BASE_DIR / "ISL_Dataset"

if not DATASET_DIR.exists():
    raise FileNotFoundError("ISL_Dataset folder not found!")

# HOG feature extractor
hog = cv2.HOGDescriptor(
    (128, 128),
    (16, 16),
    (8, 8),
    (8, 8),
    9
)

features = []
labels = []

print("Loading dataset...")

# Read images from alphabet folders
for folder in sorted(DATASET_DIR.iterdir()):

    if not folder.is_dir():
        continue

    label = folder.name

    for file in folder.iterdir():

        if file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        img = cv2.imread(str(file))

        if img is None:
            continue

        img = cv2.resize(img, (128, 128))

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        feature = hog.compute(gray).flatten()

        features.append(feature)
        labels.append(label)

# Convert into arrays
X = np.array(features)
y = np.array(labels)

print("Total images:", len(X))
print("Available alphabets:", sorted(set(y)))

if len(X) == 0:
    raise ValueError("No images found in dataset!")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model
print("\nTraining started...")

model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        C=10,
        gamma="scale"
    )
)

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nModel Training Completed!")

print(
    "Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# Save trained model
MODEL_PATH = BASE_DIR / "isl_model.pkl"

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Saved file:", MODEL_PATH)

print("\nTraining process completed!")
