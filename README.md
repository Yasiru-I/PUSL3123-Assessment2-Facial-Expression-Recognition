
# Facial Expression Recognition

## PUSL3123 - AI and Machine Learning
Assessment 2 - Group Project

## Project Overview
A deep learning application for facial expression
classification using the FER2013 dataset and
real-time webcam input.

## Technologies
- Python
- PyTorch
- Torchvision
- OpenCV
- Google Colab

## Team Responsibilities
- Member 1: Dataset Preparation and Baseline CNN
- Omira: Architecture Improvement and Dropout
- Isurini: Data Augmentation and Class Imbalance
- Kenver: Real-Time Webcam Application

## Project Status
Initial project setup completed.


## Task 1 - Data Pipeline and Baseline CNN

### Dataset

The project uses the FER2013 dataset containing
35,887 grayscale facial images across seven classes.

- Original training images: 28,709
- Training subset: 22,967
- Validation subset: 5,742
- Test images: 7,178
- Image dimensions: 48 x 48 pixels
- Validation split: 20%
- Random seed: 42

The original test dataset is kept separate from
training and model development.

### Image Preprocessing

- Grayscale conversion
- Image resizing to 48 x 48 pixels
- Conversion to PyTorch tensors
- Normalization with mean 0.5 and standard deviation 0.5
- Stratified training and validation split

### Baseline CNN Architecture

- Three convolutional layers
- ReLU activation functions
- Max pooling layers
- Fully connected classification layers
- Seven output classes
- Trainable parameters: 683,527

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Epochs | 30 |
| Random Seed | 42 |
| GPU | NVIDIA Tesla T4 |
| Training Time | 6.14 minutes |
| Best Epoch | 6 |

### Baseline Evaluation Results

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 56.34% | 56.26% |
| Macro Precision | 53.67% | 54.54% |
| Macro Recall | 51.70% | 53.13% |
| Macro F1 Score | 52.11% | 53.24% |

### Baseline Limitations

- Significant overfitting during training.
- Imbalanced distribution of expression classes.
- Low recognition performance for the fear class.
- Frequent misclassification between sad, fear,
  and neutral expressions.
- Limited facial detail in low-resolution images.

### Installation

Create and activate a Python virtual environment
on Windows CMD:

```cmd
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### Dataset Preparation

Extract the original FER2013 dataset into:

- data/train/
- data/test/

Execute the following commands:

```cmd
python src\dataset.py
python src\preprocessing.py
python src\baseline_cnn.py
```

### Model Training

Open the following notebook in Google Colab:

`notebooks/01_Baseline_CNN_Training.ipynb`

Enable a GPU runtime and mount Google Drive.

Place train.zip and test.zip inside:

`MyDrive/PUSL3123/Assessment2/`

Upload the required Python source files and
dataset_split.csv as instructed in the notebook.

Execute the notebook cells sequentially.

### Results and Model Files

- Training history: results/metrics/
- Evaluation metrics: results/metrics/
- Classification reports: results/metrics/
- Accuracy and loss curves: results/graphs/
- Confusion matrices: results/graphs/
- Trained checkpoint: models/baseline_best.pth

Dataset files and trained checkpoints are excluded
from Git version control.

The trained checkpoint is also stored in Google Drive.

### Experimental Consistency

All subsequent model improvement experiments should
use the same training and validation partitions and
evaluation metrics for controlled comparisons.
