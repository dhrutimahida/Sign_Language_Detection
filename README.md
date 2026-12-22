# Nationality Detection System

## 1. Project Description
The Nationality Detection System is a Python-based application that uses image processing and machine learning models to analyse an uploaded person's image.

The user selects a nationality category manually, and the system displays the relevant estimated results.

## 2. Features
- Upload an image.
- Preview the uploaded image.
- Select a nationality category.
- Estimate the age group.
- Detect approximate dress colour.
- Identify visible facial expressions.
- Display results through a graphical user interface (GUI).

## 3. Nationality Categories and Features

| Selected Category | Results Displayed |
|---|---|
| Indian | Age Group, Dress Colour, Expression |
| United States | Age Group, Expression |
| African Region | Dress Colour, Expression |
| Other | Expression |

**Note:** Nationality is selected manually by the user. It is not identified from facial appearance.

## 4. Technologies Used
- Python
- OpenCV
- NumPy
- Tkinter
- Pillow
- Deep Learning Models

## 5. Model Files
- opencv_face_detector.pbtxt
- opencv_face_detector_uint8.pb
- age_deploy.prototxt
- age_net.caffemodel
- face_detection_yunet_2023mar.onnx
- facial_expression_recognition_mobilefacenet_2022july.onnx

## 6. Installation Requirements
Install the following Python libraries:

- opencv-python
- numpy
- Pillow

OpenCV version used: 4.11.0.86

## 7. How to Run the Project
1. Open the project in Python IDLE.
2. Open Nationality_detection.py.
3. Press F5 to run the program.
4. Click Upload Image.
5. Select an image.
6. Choose a nationality category.
7. Click Show Result.
8. View the displayed results.

## 8. Output Screenshots
The Output_Screenshots folder contains:
- Indian_Output.png
- USA_Output.png
- African_Output.png
- Other_Output.png

## 9. Limitations
- Age estimation provides an approximate age group.
- Dress colour detection provides an approximate result.
- Expression detection identifies visible facial expressions, not a person's actual feelings.
- Results may vary depending on image quality, lighting and face visibility.

## 10. Conclusion
This project demonstrates the use of Python, OpenCV and deep learning models for image processing and facial analysis through a graphical user interface.