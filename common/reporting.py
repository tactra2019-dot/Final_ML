import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, ConfusionMatrixDisplay,
)

from common.io import atomic_write, write_csv, write_json


METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")


def scores(y, predicted, classes, probabilities=None):
    labels = list(range(len(classes)))
    result = {
        "accuracy": accuracy_score(y, predicted),
        "macro_precision": precision_score(y, predicted, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(y, predicted, labels=labels, average="macro", zero_division=0),
        "macro_f1": f1_score(y, predicted, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, predicted, labels=labels, average="weighted", zero_division=0),
    }
    if probabilities is not None:
        values = probabilities.astype("float64")
        values /= values.sum(axis=1, keepdims=True)
        result["cross_entropy"] = log_loss(y, values, labels=labels)
    return result


def save_plot(fig, path):
    try:
        atomic_write(path, lambda temp: fig.savefig(temp, dpi=240, bbox_inches="tight"))
    finally:
        plt.close(fig)


def comparisons(rows, path):
    frame = pd.DataFrame(rows)
    columns = frame.select_dtypes(include="number").columns.difference(["seed"])
    summary = frame.groupby("model", sort=False)[list(columns)].agg(["mean", "std"])
    summary.columns = ["_".join(header) for header in summary.columns]
    summary.insert(0, "runs", frame.groupby("model", sort=False).size())
    write_csv(path.with_stem(path.stem + "_runs"), frame)
    write_csv(path, summary.reset_index())
    return summary


def curves(runs, path, title):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    keys = ("loss", "val_loss", "accuracy", "val_accuracy")
    for name, paths in runs.items():
        histories = pd.concat([pd.read_csv(p) for p in paths])
        for axis, key in zip(axes.flat, keys):
            values = histories.groupby("epoch")[key].mean()
            axis.plot(values.index, values, label=name)
            axis.set(xlabel="Epoch", title=key.replace("_", " ").title())
            axis.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    save_plot(fig, path)


def bars(frame, path, title, column="validation_macro_f1_mean", deviation=None):
    fig, axis = plt.subplots(figsize=(9, max(3, len(frame) * 0.55)), layout="constrained")
    errors = frame[deviation].fillna(0) if deviation else None
    values = frame[column]
    axis.barh(frame.index, values, xerr=errors, color="#27766f", height=0.62)
    endpoints = values if errors is None else values + errors
    for index, (value, endpoint) in enumerate(zip(values, endpoints)):
        axis.text(endpoint + 0.014, index, f"{value:.4f}", va="center", fontsize=9)
    axis.invert_yaxis()
    axis.set(xlim=(0, max(1.05, endpoints.max() + 0.09)), xlabel=column.replace("_", " "), title=title)
    axis.grid(axis="x", alpha=0.2)
    save_plot(fig, path)


def gallery(images, titles, path, heading, cols=5):
    count = len(titles)
    fig, axes = plt.subplots(max(1, math.ceil(count / cols)), cols,
                             figsize=(2.5 * cols, 2.6 * max(1, math.ceil(count / cols))),
                             squeeze=False, layout="constrained")
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index < count:
            axis.imshow(images[index], cmap="gray", interpolation="nearest")
            axis.set_title(titles[index], fontsize=9)
    if count == 0:
        axes[0, 0].text(0.5, 0.5, "No examples", ha="center")
    fig.suptitle(heading)
    save_plot(fig, path)


def export_evaluation(folder, y, predicted, classes, ids, protocol, probabilities=None):
    labels = list(range(len(classes)))
    metrics = {**scores(y, predicted, classes, probabilities), **protocol, "samples": len(y)}
    report = classification_report(y, predicted, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    rows = [{"label": name, **report[name]} for name in [*classes, "macro avg", "weighted avg"]]
    write_csv(folder / "classification_report.csv", pd.DataFrame(rows))
    matrix = confusion_matrix(y, predicted, labels=labels)
    write_csv(folder / "confusion_matrix.csv", pd.DataFrame(matrix, columns=classes).assign(true=classes))
    fig, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title("Confusion matrix — " + protocol["split"])
    save_plot(fig, folder / "confusion_matrix.png")
    frame = pd.DataFrame({"id": ids, "true": np.asarray(classes)[y],
                          "predicted": np.asarray(classes)[predicted]})
    if probabilities is not None:
        frame["confidence"] = probabilities[np.arange(len(y)), predicted]
        for index, label in enumerate(classes):
            frame[f"p_{label}"] = probabilities[:, index]
    write_csv(folder / "predictions.csv", frame)
    write_json(folder / "test_metrics.json", metrics)
    return metrics, matrix, frame
