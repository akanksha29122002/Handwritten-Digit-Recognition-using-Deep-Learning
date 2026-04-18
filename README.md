# Handwritten Digit Recognition

A handwritten digit recognition project using MNIST. The deployed app lets users draw a digit from `0` to `9` in the browser and predicts the digit instantly.

## Live App

```text
https://akanksha29122002.github.io/Handwritten-Digit-Recognition-using-Deep-Learning/
```

## Project Contents

- `1. K Nearest Neighbors/`, `2. SVM/`, and `3. Random Forest Classifier/` keep the original classical ML experiments.
- `CNN_Keras/` keeps the original Keras CNN implementation.
- `dataset.zip` contains the MNIST IDX training and test files.
- `scripts/train_model.py` trains a compact softmax classifier and exports it to `docs/model.js`.
- `docs/` contains the static web app deployed with GitHub Pages.

## Browser Model

The deployed app uses a lightweight NumPy-trained softmax classifier so it can run fully in the browser without a backend or TensorFlow.js.

Current exported model performance:

- MNIST test accuracy: `0.9223`
- Training images: `60000`
- Test images: `10000`

The original project logs report these test accuracies:

- K Nearest Neighbors: `0.9680`
- SVM: `0.9779`
- Random Forest Classifier: `0.9703`

## Train The Browser Model

```bash
pip install -r requirements.txt
python scripts/train_model.py
```

## Run Locally

Open `docs/index.html` in a browser, or serve the folder:

```bash
python -m http.server 8000 --directory docs
```

Then visit:

```text
http://localhost:8000
```
