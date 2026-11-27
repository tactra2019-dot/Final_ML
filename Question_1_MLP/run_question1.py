import numpy as np
import pandas as pd
import tensorflow as tf

from common.io import ROOT, signature, study_paths, write_csv, write_json
from common.reporting import export_evaluation, gallery
from common.runtime import record_environment
from common.training import freeze, infer
from Question_1_MLP import backprop_numpy, optimizer_math
from Question_1_MLP.dataset import CLASSES, CHECKSUM, flatten, load_partition, prepare, source
from Question_1_MLP.experiments import initializations, run_study


def run(mode, config):
    out, models = study_paths("question1", mode)
    record_environment(out / "environment.json", config)
    write_json(out / "configuration.json", {"mode": mode, **config})
    backprop_numpy.demonstrate(out)
    optimizer_math.demonstrate(out)
    path = source()
    x, y, split = prepare(path, config, mode, out)
    training = (flatten(x[split["train"]]), y[split["train"]])
    validation = (flatten(x[split["validation"]]), y[split["validation"]])
    regular = (flatten(x[split["regularization_train"]]), y[split["regularization_train"]])
    weights = initializations(config, mode)
    fingerprint = lambda partition: signature(
        [CHECKSUM, split[partition].tolist(), split["validation"].tolist()])
    optimizer, main_paths, _ = run_study(
        config, mode, training, validation, weights, out, models, fingerprint("train"))
    variant, reg_paths, _ = run_study(
        config, mode, regular, validation, weights, out, models,
        fingerprint("regularization_train"), optimizer=optimizer)
    seed = config[mode]["seeds"][0]
    frozen = freeze(out / "selection.json", {
        "mode": mode, "validation_ranking": "mean validation accuracy descending, then data cross-entropy ascending",
        "checkpoint": "minimum validation objective loss; L1/L2 objective includes penalty",
        "representative_seed": seed, "seed_policy": "first configured seed fixed before validation",
        "optimizer": optimizer, "regularization": variant,
        "models": {"main": main_paths[optimizer, seed], "regularization": reg_paths[variant, seed]},
    })
    if mode == "full":
        images, labels = load_partition(path, official_test=True)
        ids = np.arange(len(labels))
        split_name = "official_mnist_test"
    else:
        ids = split["quick_holdout"]
        images, labels = x[ids], y[ids]
        split_name = "development_quick_holdout"
    features = flatten(images)
    statistics = pd.read_csv(out / "dataset_statistics.csv")
    holdout_rows = pd.DataFrame([{"partition": split_name, "label": i, "count": int((labels == i).sum())}
                                 for i in range(10)])
    write_csv(out / "dataset_statistics.csv", pd.concat([statistics, holdout_rows]).drop_duplicates())
    all_metrics = {}
    for key, record in frozen["frozen_models"].items():
        folder = out if key == "main" else out / "regularization_final"
        model = tf.keras.models.load_model(ROOT / record["path"], compile=False)
        probs, latency = infer(model, features, config["mlp_batch"])
        predicted = probs.argmax(axis=1)
        metrics, _, frame = export_evaluation(folder, labels, predicted, CLASSES, ids, {
            "model": optimizer if key == "main" else variant, "split": split_name, "seed": seed,
            "inference_ms_per_sample": latency, "inference_batch_size": config["mlp_batch"],
        }, probs)
        all_metrics[key] = metrics
        for label, mask in (("correct", predicted == labels), ("incorrect", predicted != labels)):
            selected = np.flatnonzero(mask)[:15]
            gallery(images[selected], [f"{labels[i]} → {predicted[i]}  ({probs[i, predicted[i]]:.1%})"
                                        for i in selected], folder / f"{label}_examples.png",
                    f"MNIST {label} predictions — {split_name}")
    write_json(out / "summary.json", {"selection": frozen, "evaluation": all_metrics})
    print(f"Question 1 {mode}: {optimizer} accuracy {all_metrics['main']['accuracy']:.4f}", flush=True)
