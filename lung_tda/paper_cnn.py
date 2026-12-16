"""Reproducible CNN comparison, with a separate development-only validation fold."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .splitting import checked_splits

CLASSES = ("benign", "malignant", "normal")
SEED = 42


def cnn_input(pixels):
    return cv2.resize(pixels, (100, 100), interpolation=cv2.INTER_AREA).astype("float32")[..., None] / 255


def build_cnn():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    layers = tf.keras.layers
    model = tf.keras.Sequential([layers.Input((100, 100, 1))])
    for channels in (32, 64, 64):
        model.add(layers.Conv2D(channels, 3, activation="relu"))
        model.add(layers.MaxPooling2D(2))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(32, activation="relu"))
    model.add(layers.Dense(3, activation="softmax"))
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def arrays(rows, folder):
    def load(r):
        with Image.open(folder / r["output"]) as im:
            a = np.array(im)
        if hashlib.sha256(a.tobytes()).hexdigest() != r["pixel_hash"]:
            raise ValueError("Processed image content changed")
        return cnn_input(a)
    return np.stack([load(r) for r in rows])


def cnn_split(rows):
    if any(r["split"] != "development" for r in rows):
        raise ValueError("Training must use development rows only")
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    groups = [r["pixel_hash"] for r in rows]
    train, val = checked_splits(y, groups, 5, SEED)[0]
    return y, train, val


def checkpoint_id(rows, epochs):
    encoded = [(r["pixel_hash"], r["label"], r["split"]) for r in rows]
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(json.dumps([encoded, epochs]).encode())
    return digest.hexdigest()


def train_cnn(rows, folder, output, epochs=100, reuse=True):
    """Persist best validation weights. Never inspect the held-out labels during fitting."""
    key = checkpoint_id(rows, epochs)
    y, train, val = cnn_split(rows)
    output.mkdir(exist_ok=True, parents=True)
    meta = output / "cnn_history.json"
    weights = output / "cnn_weights.npz"
    if reuse and meta.exists() and weights.exists():
        history = json.loads(meta.read_text(encoding="utf-8"))
        if history["key"] == key and history["weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest():
            return history
    import tensorflow as tf
    x = arrays(rows, folder)
    labels = np.eye(len(CLASSES), dtype="float32")[y]
    model = build_cnn()
    # Explicit datasets keep thread and memory use bounded on laptops.
    def dataset(ids, shuffle):
        ds = tf.data.Dataset.from_tensor_slices((x[ids], labels[ids]))
        if shuffle:
            ds = ds.shuffle(len(ids), seed=SEED, reshuffle_each_iteration=True)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        return ds.batch(32).with_options(options)
    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if epoch == 0 or (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs}, validation loss {logs['val_loss']:.4f}", flush=True)
    best = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=epochs, restore_best_weights=True)
    start = perf_counter()
    fit = model.fit(dataset(train, True), validation_data=dataset(val, False),
                    epochs=epochs, callbacks=[best, Progress()], verbose=0)
    duration = perf_counter() - start
    np.savez(weights, *model.get_weights())
    history = {"key": key, "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
               "train": len(train), "validation": len(val), "history": fit.history,
               "best_epoch": int(np.argmin(fit.history["val_loss"])) + 1,
               "tensorflow": tf.__version__, "fit_seconds": duration}
    meta.write_text(json.dumps(history, allow_nan=False, indent=2), encoding="utf-8")
    return history


def predict_cnn(images, path):
    """Fast CPU inference with Keras weights. Cross-correlate valid windows then pool."""
    with np.load(path, allow_pickle=False) as z:
        weights = [z[f"arr_{i}"] for i in range(12)]
    result = []
    for image in images:
        x = image
        for i in (0, 2, 4):
            kernel, bias = weights[i:i+2]
            patches = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(0, 1))
            h, w = patches.shape[:2]
            matrix = patches.transpose(0, 1, 3, 4, 2).reshape(h*w, -1)
            x = (matrix @ kernel.reshape(-1, len(bias)) + bias).reshape(h, w, -1)
            x = x[:h//2*2, :w//2*2].reshape(h//2, 2, w//2, 2, -1).max(axis=(1, 3))
            x = np.maximum(x, 0)
        x = x.ravel()
        for i in (6, 8):
            x = np.maximum(x @ weights[i] + weights[i+1], 0)
        logits = x @ weights[10] + weights[11]
        p = np.exp(logits - logits.max())
        result.append(p / p.sum())
    return np.stack(result)
