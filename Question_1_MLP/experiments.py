import tensorflow as tf

from common.reporting import bars, comparisons, curves
from common.training import keras_run
from Question_1_MLP.dataset import CLASSES
from Question_1_MLP.models import compile_model, mlp


def initializations(config, mode):
    weights = {}
    for seed in config[mode]["seeds"]:
        tf.keras.utils.set_random_seed(seed)
        weights[seed] = mlp(config).get_weights()
    return weights


def run_study(config, mode, training, validation, weights, out, models, split_signature, optimizer=None):
    if optimizer is None:
        study = "optimizer"
        variants = {name: (name, "baseline") for name in config["mlp_optimizers"]}
        epochs = config[mode]["mlp_epochs"]
    else:
        study = "regularization"
        variants = {name: (optimizer, name) for name in ("baseline", "l1", "l2", "dropout", "early_stopping")}
        epochs = config[mode]["regularization_epochs"]
    rows, checkpoints, histories = [], {}, {}
    for label, (method, regularization) in variants.items():
        run = f"{study}_{label}"
        for seed, weights_for_seed in weights.items():
            patience = config["early_patience"] if regularization == "early_stopping" else None
            parameters = config["mlp_optimizers"][method]
            metrics, model_path, history = keras_run(
                run, seed, lambda: compile_model(mlp(config, regularization), method, parameters),
                training, validation, CLASSES, out, models, {
                    "data_signature": split_signature, "batch": config["mlp_batch"], "epochs": epochs,
                    "optimizer": method, "optimizer_parameters": parameters, "hidden": config["mlp_hidden"],
                    "regularization": regularization, "l1": config["l1"], "l2": config["l2"],
                    "dropout": config["mlp_dropout"], "early_stopping_patience": patience,
                    "initialization": "shared Glorot uniform weights for each seed",
                    "checkpoint": "minimum validation objective loss",
                }, initial_weights=weights_for_seed, patience=patience)
            rows.append({**metrics, "model": label})
            checkpoints[label, seed] = model_path
            histories.setdefault(label, []).append(history)
    for seed in weights:
        digests = {row["initial_weights_sha256"] for row in rows if row["seed"] == seed}
        if len(digests) != 1:
            raise ValueError(f"Unpaired initial weights for seed {seed}")
    summary = comparisons(rows, out / f"{study}_comparison.csv")
    bars(summary, out / f"{study}_comparison.png", f"MNIST {study} validation — {mode}",
         "validation_accuracy_mean", "validation_accuracy_std")
    curves(histories, out / ("learning_curves.png" if study == "optimizer" else "regularization_learning_curves.png"),
           f"MNIST {study} learning curves — {mode}")
    winner = summary.sort_values(["validation_accuracy_mean", "validation_cross_entropy_mean"],
                                 ascending=[False, True], kind="stable").index[0]
    return winner, checkpoints, summary
