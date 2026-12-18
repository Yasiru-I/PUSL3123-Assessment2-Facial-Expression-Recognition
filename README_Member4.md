# Member 4 - Real-Time Facial Expression Recognition

PUSL3123 - AI and Machine Learning | Assessment 2 | Group 37

## Overview

The webcam application uses the selected Strategy 03 (Data Augmentation) CNN to classify visible facial expressions in real time. It detects frontal faces using OpenCV's Haar cascade classifier, processes face crops and displays the predicted expression with a confidence percentage. The application uses an existing trained model; no retraining is required.

## Required files

Place this guide and `requirements_member4.txt` in the project root. Keep the existing group README and requirements file.

```text
PUSL3123-Assessment2-Facial-Expression-Recognition/
├── README_Member4.md
├── requirements_member4.txt
├── src/ 
│   └── realtime_webcam.py
└── models/
    └── augmentation_best.pth
```

The webcam script includes the CNN architecture needed to load the selected checkpoint. The FER2013 dataset is not required for webcam inference. The checkpoint must be present locally because the repository's `.gitignore` excludes model weights by default. Only load the trusted checkpoint supplied by the team.

## Installation (Windows CMD)

Open the project root in VS Code and select a Command Prompt terminal. For a fresh environment, run:

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements_member4.txt
```

If the group's virtual environment is already installed, activate it and check the dependencies instead:

```cmd
.venv\Scripts\activate.bat
python -c "import torch, torchvision, cv2, numpy, PIL; print('All dependencies OK')"
```

The separate requirements file lists the packages needed for webcam inference, not the full training and evaluation workflow. Use the original group requirements file for the entire project. Package versions are unpinned because exact versions from the tested environment were not recorded in the supplied archive.

## Running the application

From the project root, run:

```cmd
python src\realtime_webcam.py
```

The script selects CUDA if available; otherwise it uses the CPU. Webcam index 0 is used by default. A window displays a green bounding box, predicted expression and confidence percentage for detected faces. Click the video window and press `q` or `Esc`, or close the window, to exit.

## Model and preprocessing

- Model: Baseline CNN architecture trained with Strategy 03 (Data Augmentation).
- Convolutional filters: 32, 64, 128.
- Classifier: 4,608 input features, 128 hidden units and 7 outputs.
- Input: grayscale face crop resized to 48 × 48 pixels.
- Normalization: mean 0.5, standard deviation 0.5.
- Output class order: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.
- Prediction: softmax probabilities, averaged over up to six recent predictions; the highest probability determines the displayed class and confidence.

## Selected model evaluation

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.6116 | 0.6062 |
| Macro precision | 0.5988 | 0.5832 |
| Macro recall | 0.5541 | 0.5577 |
| Macro F1 | 0.5649 | 0.5628 |

The best validation checkpoint was selected at epoch 29. The held-out test set contains 7,178 images. These are offline FER2013 results, not webcam accuracy or a guarantee that any individual prediction is correct.

Sources: `results/metrics/augmentation_metrics.csv`, `results/metrics/ablation_results.csv`, `results/metrics/final_selected_test_metrics.csv`, and `results/graphs/final_selected_test_report.csv`.

## Demonstration and limitations

Use one person in front of the webcam, with sufficient lighting and a frontal face. Try several expressions and confirm that the bounding box, predicted label and confidence appear. Move out of frame to check that detection stops. Exit using `q` or `Esc`.

Low lighting, occlusion, pose and differences between FER2013 images and live webcam images can reduce performance. The current smoothing buffer is shared across detections, so results for multiple simultaneous faces may become mixed; the single-person demonstration is recommended. Model outputs describe visually predicted expressions, not a person's actual emotional state. A confidence percentage is a model score, not measured webcam accuracy.

## Troubleshooting

- Import error: activate the virtual environment and install the webcam requirements.
- Missing checkpoint: restore `models/augmentation_best.pth` from the team's saved trained model.
- Camera cannot open: close other camera applications, check Windows camera permissions and confirm the camera index in the script.
- Window not visible: run locally on a desktop with camera access; use `opencv-python` rather than the headless variant.
