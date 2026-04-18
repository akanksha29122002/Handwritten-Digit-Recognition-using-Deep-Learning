from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASET_ZIP = ROOT / "dataset.zip"
OUTPUT_PATH = ROOT / "docs" / "model.js"
RANDOM_SEED = 42
EPOCHS = 35
BATCH_SIZE = 512
LEARNING_RATE = 0.45
L2_STRENGTH = 0.0008


def read_idx_images(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    raw = archive.read(name)
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"{name} is not an IDX image file.")
    data = np.frombuffer(raw, dtype=np.uint8, offset=16)
    return data.reshape(count, rows * cols).astype(np.float32) / 255.0


def read_idx_labels(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    raw = archive.read(name)
    magic, count = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"{name} is not an IDX label file.")
    return np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)


def load_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with zipfile.ZipFile(DATASET_ZIP) as archive:
        x_train = read_idx_images(archive, "train-images-idx3-ubyte")
        y_train = read_idx_labels(archive, "train-labels-idx1-ubyte")
        x_test = read_idx_images(archive, "t10k-images-idx3-ubyte")
        y_test = read_idx_labels(archive, "t10k-labels-idx1-ubyte")
    return x_train, y_train, x_test, y_test


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def train_softmax(x_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(RANDOM_SEED)
    weights = rng.normal(0, 0.01, size=(x_train.shape[1], 10)).astype(np.float32)
    bias = np.zeros(10, dtype=np.float32)

    for epoch in range(EPOCHS):
        indices = rng.permutation(len(x_train))
        for start in range(0, len(indices), BATCH_SIZE):
            batch_indices = indices[start : start + BATCH_SIZE]
            batch_x = x_train[batch_indices]
            batch_y = y_train[batch_indices]
            probabilities = softmax(batch_x @ weights + bias)
            probabilities[np.arange(len(batch_y)), batch_y] -= 1
            probabilities /= len(batch_y)

            gradient_w = batch_x.T @ probabilities + L2_STRENGTH * weights
            gradient_b = probabilities.sum(axis=0)
            weights -= LEARNING_RATE * gradient_w
            bias -= LEARNING_RATE * gradient_b

        if epoch in {0, 9, 19, EPOCHS - 1}:
            train_accuracy = accuracy(x_train[:10000], y_train[:10000], weights, bias)
            print(f"epoch={epoch + 1} sample_accuracy={train_accuracy:.4f}")

    return weights, bias


def accuracy(x: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> float:
    predictions = np.argmax(x @ weights + bias, axis=1)
    return float(np.mean(predictions == y))


def confusion_matrix(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: np.ndarray
) -> list[list[int]]:
    predictions = np.argmax(x @ weights + bias, axis=1)
    matrix = np.zeros((10, 10), dtype=int)
    for actual, predicted in zip(y, predictions):
        matrix[int(actual), int(predicted)] += 1
    return matrix.tolist()


def main() -> None:
    x_train, y_train, x_test, y_test = load_mnist()
    weights, bias = train_softmax(x_train, y_train)
    test_accuracy = accuracy(x_test, y_test, weights, bias)
    sample_accuracy = accuracy(x_train[:10000], y_train[:10000], weights, bias)

    payload = {
        "name": "MNIST softmax digit classifier",
        "inputShape": [28, 28],
        "classes": list(range(10)),
        "weights": np.round(weights.T, 6).tolist(),
        "bias": np.round(bias, 6).tolist(),
        "metrics": {
            "testAccuracy": round(test_accuracy, 4),
            "sampleTrainAccuracy": round(sample_accuracy, 4),
            "confusionMatrix": confusion_matrix(x_test, y_test, weights, bias),
        },
        "training": {
            "trainRows": int(len(x_train)),
            "testRows": int(len(x_test)),
            "epochs": EPOCHS,
            "batchSize": BATCH_SIZE,
            "learningRate": LEARNING_RATE,
            "l2Strength": L2_STRENGTH,
            "randomSeed": RANDOM_SEED,
        },
    }

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(
        "window.DIGIT_MODEL = "
        + json.dumps(payload, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT_PATH),
                "testAccuracy": payload["metrics"]["testAccuracy"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
