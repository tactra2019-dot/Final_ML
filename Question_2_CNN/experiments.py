import pandas as pd

from common.io import write_csv
from common.reporting import bars, comparisons, curves
from common.training import keras_run
from Question_2_CNN.cnn_models import cnn
from Question_2_CNN.download_dataset import CLASSES

ARCHITECTURES = ("basic", "deep", "regularized")
IMPROVEMENTS = ("augmentation", "augmentation_schedule")


def candidates(config, mode, architectures, training, validation, out, models, identity, existing=None):
    runs = {} if existing is None else existing.copy()
    for name, architecture in architectures.items():
        augment = name in IMPROVEMENTS
        schedule = config["schedule"] if name == "augmentation_schedule" else None
        for seed in config[mode]["cnn_seeds"]:
            metrics, model, history = keras_run(
                name, seed, lambda: cnn(config, architecture, seed, augment),
                training, validation, CLASSES, out, models, {
                    "data_signature": identity, "batch": config["cnn_batch"], "epochs": config[mode]["cnn_epochs"],
                    "architecture": architecture, "resizing": "Pillow bilinear RGB square",
                    "image_size": config["image_size"], "rescaling": 1 / 255,
                    "optimizer": "Adam", "learning_rate": config["cnn_learning_rate"],
                    "beta_1": 0.9, "beta_2": 0.999, "epsilon": 1e-7, "dropout": config["cnn_dropout"],
                    "augmentation": config["augmentation"] if augment else None,
                    "schedule": schedule, "checkpoint": "minimum validation cross-entropy",
                }, schedule=schedule)
            runs[name, seed] = (metrics, model, history)
    return runs


def summarize(runs, out, study, mode):
    rows = [entry[0] for entry in runs.values()]
    summary = comparisons(rows, out / f"{study}_comparison.csv")
    histories = {}
    for (name, _), (_, _, path) in runs.items():
        histories.setdefault(name, []).append(path)
    curves(histories, out / ("learning_curves.png" if study == "cnn" else "improvement_learning_curves.png"),
           f"TrashNet {study} learning curves — {mode}")
    bars(summary, out / f"{study}_comparison.png", f"TrashNet {study} validation — {mode}",
         deviation="validation_macro_f1_std")
    winner = summary.sort_values(["validation_macro_f1_mean", "validation_cross_entropy_mean"],
                                 ascending=[False, True], kind="stable").index[0]
    if study == "improvement":
        columns = [f"{key}_mean" for key in (
            "validation_accuracy", "validation_macro_precision", "validation_macro_recall",
            "validation_macro_f1", "validation_loss", "generalization_gap", "training_seconds")]
        delta = summary[columns] - summary[columns].iloc[0]
        write_csv(out / "improvement_deltas.csv", delta.reset_index())
    return winner, summary


def improvements(config, mode, selected, base, training, validation, out, models, identity):
    unaugmented = {key: entry for key, entry in base.items() if key[0] == selected}
    runs = candidates(config, mode, dict.fromkeys(IMPROVEMENTS, selected), training,
                      validation, out, models, identity, existing=unaugmented)
    for seed in config[mode]["cnn_seeds"]:
        digests = {entry[0]["initial_weights_sha256"] for key, entry in runs.items() if key[1] == seed}
        if len(digests) != 1:
            raise ValueError(f"Improvement variants do not share the same initial weights for {seed}")
    return runs
