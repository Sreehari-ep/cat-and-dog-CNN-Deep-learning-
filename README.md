# Cat vs Dog Image Classifier — CNN with TensorFlow/Keras

> A deep learning project that classifies images of cats and dogs using a Convolutional Neural Network (CNN) built from scratch with TensorFlow and Keras.

---

## Project Overview

This project implements a **binary image classification** pipeline to distinguish between cats and dogs using a custom-designed CNN architecture. It covers the full ML workflow — from data preprocessing and augmentation, through model training with early stopping, to single-image prediction and model persistence.

---

## Model Architecture

Two CNN architectures are explored in the notebook:

### Architecture 1 — Baseline CNN

| Layer | Details |
|---|---|
| Conv2D | 32 filters, (3×3), ReLU |
| MaxPooling2D | (2×2) |
| Conv2D | 64 filters, (3×3), ReLU |
| MaxPooling2D | (2×2) |
| Flatten | — |
| Dense | 128 units, ReLU |
| Dropout | 0.5 |
| Dense (Output) | 1 unit, Sigmoid |

### Architecture 2 — Deeper CNN

Adds an additional convolutional block (`Conv2D(128)` + `MaxPooling2D`) before the fully connected layers for richer feature extraction.

- **Input Shape**: `(128, 128, 3)`
- **Optimizer**: Adam
- **Loss**: Binary Crossentropy
- **Output**: Sigmoid (probability score → Cat or Dog)

---

## Workflow

```
Raw Images → Data Augmentation → CNN Training → Evaluation → Prediction
```

1. **Data Preprocessing** — `ImageDataGenerator` with rescaling (1/255), shear, zoom, and horizontal flip for training; rescale-only for testing
2. **Model Building** — Sequential CNN with Conv → Pool → Dense blocks
3. **Training** — Up to 15 epochs with `EarlyStopping` (patience=3, monitors `val_loss`, restores best weights)
4. **Evaluation** — Accuracy & loss curves plotted; model evaluated on the test set
5. **Prediction** — Single image inference with threshold-based class assignment
6. **Model Persistence** — Saved and reloaded as `cat_dog_cnn.h5`

---

## Training Visualizations

The notebook generates:
- **Accuracy Curve** — Train vs Validation accuracy across epochs
- **Loss Curve** — Train vs Validation loss across epochs

---

## Dataset

This project uses the **Kaggle Dogs vs Cats** dataset.

```
dataset/
├── training_set/
│   ├── cats/
│   └── dogs/
└── test_set/
    ├── cats/
    └── dogs/
```

> Download from Kaggle: [Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats/data)

After downloading, update the dataset paths in the notebook:

```python
train_path = "path/to/your/training_set"
test_path  = "path/to/your/test_set"
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.x | Core language |
| TensorFlow / Keras | Model building & training |
| NumPy | Array manipulation |
| Pandas | Utility data handling |
| Matplotlib | Training visualizations |

---

##  Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/cat-dog-cnn.git
cd cat-dog-cnn
```

### 2. Install dependencies

```bash
pip install tensorflow numpy pandas matplotlib
```

### 3. Set dataset paths

Open `CNN_Deep_Learning.ipynb` and update:

```python
train_path = "path/to/training_set"
test_path  = "path/to/test_set"
```

### 4. Run the notebook

```bash
jupyter notebook CNN_Deep_Learning.ipynb
```

---

##  Prediction Logic

```python
score = model.predict(img_arr)[0][0]

if score >= 0.51:
    print("Dog 🐶")
elif score <= 0.50:
    print("Cat 🐱")
else:
    print("Unknown Object")
```

---

##  Project Structure

```
cat-dog-cnn/
├── CNN_Deep_Learning.ipynb   # Main notebook
├── cat_dog_cnn.h5            # Saved model (generated after training)
└── README.md
```

---

## Key Concepts Demonstrated

- Convolutional feature extraction (Conv2D + MaxPooling)
- Data augmentation to reduce overfitting
- Dropout regularization (0.5)
- Early stopping with best-weight restoration
- Binary classification with Sigmoid activation
- Model saving/loading with Keras `.h5` format
- Single-image inference pipeline
