"""Deterministic grouped splits with explicit class and overlap checks."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from .data import LABELS
from sklearn.model_selection import StratifiedGroupKFold


def checked_splits(y, groups, folds, seed):
    y, groups = np.asarray(y), np.asarray(groups)
    if folds < 2:
        raise ValueError("At least two folds are required")
    classes = set(y)
    if any(len(set(groups[y == label])) < folds for label in classes):
        raise ValueError(f"Each class needs at least {folds} independent groups")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(y)), y, groups))
    for train, valid in splits:
        if set(groups[train]) & set(groups[valid]):
            raise ValueError("Data split has group overlap")
        if set(y[train]) != classes or set(y[valid]) != classes:
            raise ValueError("A fold is missing classes; use fewer folds or obtain more independent groups")
    return splits


def metrics(truth, prediction):
    return {
        "correct": int(np.sum(truth == prediction)),
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro", labels=LABELS)),
        "confusion_matrix": confusion_matrix(truth, prediction, labels=LABELS).tolist(),
    }
