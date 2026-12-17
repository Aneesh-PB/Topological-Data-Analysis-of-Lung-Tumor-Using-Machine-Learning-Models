"""Evaluate the existing CNN on the project development folds with inner validation."""
import numpy as np
from . import paper_cnn as cnn
from .paper_study import scores


def compare(rows, folds, base, output, epochs=100, reuse=True):
    """Refit on each outer training set. Never reuse a model trained on the outer fold."""
    folds = np.asarray(folds)
    if (len(folds) != len(rows) or set(folds) != {0, 1, 2}
            or any(r["split"] != "development" or r["status"] != "accepted" for r in rows)):
        raise ValueError("Expected the three development folds")
    groups = np.array([r["pixel_hash"] for r in rows])
    truth = np.array([cnn.CLASSES.index(r["label"]) for r in rows])
    probabilities = np.empty((len(rows), 3))
    history = []
    for k in range(3):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        if set(groups[tr]) & set(groups[va]):
            raise ValueError("Duplicate slice in the outer validation set")
        print("CNN outer fold", k + 1, flush=True)
        folder = output / f"fold_{k}"
        fit = cnn.train_cnn([rows[i] for i in tr], base, folder, epochs=epochs, reuse=reuse)
        x = cnn.arrays([rows[i] for i in va], base)
        probabilities[va] = cnn.predict_cnn(x, folder / "cnn_weights.npz")
        history.append({"fold": k + 1, "best_epoch": fit["best_epoch"],
                        **scores(truth[va], probabilities[va])})
    return {"folds": history, "pooled": scores(truth, probabilities)}, probabilities
