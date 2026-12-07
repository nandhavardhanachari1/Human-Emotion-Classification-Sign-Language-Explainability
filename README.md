
<div align="center">

# HUMAN EMOTION CLASSIFICATION
# & SIGN LANGUAGE DETECTION

### An Integrated Deep Learning and Computer Vision System

**Real-Time Emotion Recognition | Sign Language Classification | Explainable AI**

<br>

<img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white" />
<img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white" />
<img src="https://img.shields.io/badge/Deep%20Learning-CNN-purple" />
<img src="https://img.shields.io/badge/Domain-Artificial%20Intelligence-black" />

<br><br>

**Bridging Human Communication and Artificial Intelligence Through Visual Recognition**

</div>

---

# 1. Project Overview

Human communication involves facial expressions and hand gestures. Recognizing these visual signals can help develop more accessible and intelligent human-computer interaction systems.

The **Human Emotion Classification and Sign Language Detection with Explainability** project is an integrated AI-based application that combines facial emotion classification and sign-language gesture recognition using Deep Learning and Computer Vision.

The system processes visual input from a webcam, identifies facial expressions, classifies hand gestures, and displays the corresponding predictions. Its combined detection module brings both recognition capabilities into a single application.

The project focuses on exploring real-time visual recognition and the potential of explainable AI techniques for interpreting model predictions.

# 2. Project Highlights

| Module | Functionality |
|---|---|
| Emotion Recognition | Classifies facial expressions using a trained Deep Learning model |
| Sign Language Recognition | Identifies hand gestures and predicts sign-language classes |
| Combined Recognition | Integrates emotion and sign predictions in one application |
| Face Detection | Uses OpenCV Haar Cascade |
| Image Processing | Prepares webcam input for model inference |
| Prediction Display | Shows predicted labels and confidence scores where supported |
| Explainable AI | Provides a foundation for interpreting model predictions |

# 3. Project Demonstration

## Combined Emotion and Sign Language Detection

The combined module brings both recognition capabilities together in one application.

<div align="center">
  <img src="https://github.com/user-attachments/assets/30527a2c-78aa-4aa2-8e15-6b30f6609e16" width="95%" alt="Combined Emotion and Sign Language Detection"/>
  <p><em>Figure 1: Combined Emotion and Sign Language Detection Output</em></p>
</div>

# 4. Project Output Gallery

The following screenshots demonstrate the individual recognition modules and combined application.

## 4.1 Sign Language Detection

<div align="center">
  <img src="https://github.com/user-attachments/assets/87024656-d7ed-44f2-8697-494d484d7fc8" width="95%" alt="Sign Language Detection Output 1"/>
  <p><em>Figure 2: Sign Language Recognition</em></p>
</div>

<div align="center">
  <img src="https://github.com/user-attachments/assets/18bf020f-facb-4c98-bca8-2ab5e79ec9d7" width="95%" alt="Sign Language Detection Output 2"/>
  <p><em>Figure 3: Sign Language Classification Result</em></p>
</div>

## 4.2 Human Emotion Detection

<div align="center">
  <img src="https://github.com/user-attachments/assets/ec55faae-c220-4128-9bea-6257078c3372" width="95%" alt="Human Emotion Detection Output 1"/>
  <p><em>Figure 4: Facial Emotion Recognition</em></p>
</div>

<div align="center">
  <img src="https://github.com/user-attachments/assets/df1c6a2c-0c38-4a52-988d-0de0aa01e05a" width="95%" alt="Human Emotion Detection Output 2"/>
  <p><em>Figure 5: Emotion Classification Result</em></p>
</div>

## 4.3 Additional Sign Language Detection Output

<div align="center">
  <img src="https://github.com/user-attachments/assets/64a8d37d-e294-481f-8469-94bc6c660b46" width="95%" alt="Additional Sign Language Detection Output"/>
  <p><em>Figure 6: Additional Sign Language Recognition Result</em></p>
</div>

# 5. Technology Stack

| Technology | Role in the Project |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep Learning framework |
| Keras | Neural network model development and inference |
| OpenCV | Webcam access and image processing |
| NumPy | Numerical computations |
| CNN | Image classification architecture |
| Haar Cascade | Facial region detection |
| Matplotlib | Data visualization |

# 6. System Architecture

```text
                 WEBCAM INPUT
                       |
                       v
               IMAGE PREPROCESSING
                       |
              +--------+--------+
              |                 |
              v                 v
        FACE DETECTION     HAND GESTURE INPUT
              |                 |
              v                 v
        FACE EXTRACTION    HAND IMAGE PROCESSING
              |                 |
              v                 v
        EMOTION MODEL      SIGN LANGUAGE MODEL
              |                 |
              v                 v
        EMOTION LABEL       SIGN PREDICTION
              |                 |
              +--------+--------+
                       |
                       v
              COMBINED PREDICTION
                       |
                       v
                RESULT DISPLAY
```

# 7. How the System Works

## 7.1 Facial Emotion Classification

1. Capture a frame using the webcam.
2. Detect the face using the Haar Cascade classifier.
3. Extract the detected facial region.
4. Convert the face image to grayscale.
5. Resize and normalize the image according to the trained model's input requirements.
6. Pass the processed image to the emotion classification model.
7. Display the predicted emotion.

## 7.2 Sign Language Classification

1. Capture the webcam frame.
2. Prepare the hand gesture image.
3. Resize and normalize the input image.
4. Pass the processed image to the trained sign-language model.
5. Map the model output to its corresponding class label.
6. Display the predicted sign.

## 7.3 Combined Detection

The combined application integrates both trained models into a unified recognition workflow.

The application processes facial and hand gesture information and displays the corresponding emotion and sign-language predictions within one interface.

**Implementation consideration:** If the sign-language model was trained on isolated hand images, the combined application should detect and crop the hand region before classification.

# 8. Project Directory Structure

The following structure illustrates the intended organization. Adjust the file paths to match the actual repository.

```text
Human-Emotion-Classification-Sign-Language-Explainability/
│
├── data/
│   └── sign_language/
│
├── models/
│   ├── emotion_model.h5
│   └── sign_language_model.h5
│
├── src/
│   ├── emotion_webcam.py
│   ├── sign_language_webcam.py
│   └── combined_webcam.py
│
├── outputs/
│   ├── combined_detection.png
│   ├── emotion_detection.png
│   ├── emotion_detection.png (2).png
│   ├── sign_language_detection.png
│   ├── sign_language_detection.png (2).png
│   └── sign_language_detection.png (3).png
│
├── app.py
├── run_webcam.py
├── train_sign_model.py
├── test_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

# 9. Installation and Setup

## Prerequisites

- Python 3.9 or a version compatible with the installed TensorFlow release.
- Webcam or camera device.
- Windows, Linux, or another compatible operating system.
- Required trained model files.

## Step 1: Clone the Repository

```bash
git clone https://github.com/nandhavardhanachari1/Human-Emotion-Classification-Sign-Language-Explainability.git
```

## Step 2: Navigate to the Project

```bash
cd Human-Emotion-Classification-Sign-Language-Explainability
```

## Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

## Step 4: Activate the Environment

**Windows PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows CMD**

```cmd
venv\Scripts\activate
```

## Step 5: Install Dependencies

```bash
pip install tensorflow opencv-python numpy matplotlib
```

Alternatively, install from the requirements file:

```bash
pip install -r requirements.txt
```

# 10. Running the Application

Execute the appropriate Python script from the repository root.

### Emotion Detection

```bash
python src/emotion_webcam.py
```

### Sign Language Detection

```bash
python src/sign_language_webcam.py
```

### Combined Emotion and Sign Language Detection

```bash
python src/combined_webcam.py
```

If the project uses `app.py` or `run_webcam.py` as its actual entry point, use the corresponding command instead.

**Note:** Press `Q` to close the webcam window if supported by the application.

# 11. Model and Dataset Information

The project uses trained Deep Learning models for facial emotion classification and sign-language recognition.

Expected model files:

- `emotion_model.h5`
- `sign_language_model.h5`

The actual model paths must match the configuration in the Python scripts.

### Dataset Considerations

- Use the appropriate facial emotion dataset for model training.
- Use the corresponding sign-language image dataset.
- Maintain the original class-to-index mapping.
- Apply the same preprocessing during training and inference.

Large datasets, virtual environments, and oversized model files should not be committed directly to GitHub. Provide separate download instructions when necessary.

# 12. Explainable Artificial Intelligence

Explainable AI aims to make Deep Learning predictions easier to interpret.

Potential approaches for this project include:

- **Grad-CAM:** Visualizes image regions contributing to CNN predictions.
- **Feature Visualization:** Helps inspect learned neural network representations.
- **Prediction Analysis:** Examines the model's output and confidence scores.

These techniques should only be described as implemented features after they have been integrated and tested with the actual models.

# 13. Applications

- Assistive communication technologies.
- Sign-language learning systems.
- Human-computer interaction.
- Facial expression classification.
- AI-based accessibility applications.
- Computer Vision and Deep Learning research.

# 14. Limitations

- Recognition quality depends on the training dataset and model performance.
- Lighting, camera quality, background, and positioning can affect predictions.
- The system recognizes only classes represented in the training data.
- Static gesture classification does not automatically translate continuous sign-language sentences.
- Model confidence scores do not guarantee prediction correctness.
- Facial expressions should not be treated as definitive measurements of a person's internal emotional state.

# 15. Future Enhancements

- Develop a modern web-based dashboard.
- Integrate hand detection and gesture-region extraction.
- Support dynamic sign-language recognition.
- Implement and evaluate Grad-CAM explainability.
- Add voice and text-to-speech functionality.
- Improve real-time inference performance.
- Expand and balance training datasets.
- Support additional sign languages.

# 16. Contributing

Contributions, suggestions, and improvements are welcome.

Before submitting changes, verify:

- Model input dimensions and preprocessing.
- Model paths and dataset paths.
- Class-label mappings.
- Webcam compatibility.
- Prediction output and screenshot accuracy.

# 17. Author

<div align="center">

### Nandhavardhan Achari

**Artificial Intelligence | Deep Learning | Computer Vision**

[GitHub Profile](https://github.com/nandhavardhanachari1)

[Project Repository](https://github.com/nandhavardhanachari1/Human-Emotion-Classification-Sign-Language-Explainability)

</div>

---

<div align="center">

**HUMAN EMOTION CLASSIFICATION & SIGN LANGUAGE DETECTION**

*Combining Artificial Intelligence and Computer Vision for Accessible Human Communication.*

</div>
# Human-Emotion-Classification-Sign-Language-Explainability
