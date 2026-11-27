import time

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from common.io import ROOT, atomic_write, write_csv, write_json
from common.reporting import bars, export_evaluation, gallery
from common.training import infer
from Question_2_CNN import traditional_ml
from Question_2_CNN.download_dataset import CLASSES
from Question_2_CNN.preprocessing import load_images


def analyze(out, matrix, frame, selected, split):
    errors = frame.loc[frame["true"] != frame["predicted"]]
    write_csv(out / "misclassified_predictions.csv", errors)
    counts = pd.read_csv(out / "dataset_statistics.csv").set_index("label")
    report = pd.read_csv(out / "classification_report.csv").set_index("label")
    confused = sorted(((int(matrix[i, j]), a, b) for i, a in enumerate(CLASSES)
                       for j, b in enumerate(CLASSES) if i != j and matrix[i, j]), reverse=True)
    text = [
        f"# TrashNet error analysis for {selected}", "",
        f"Evaluation split {split} contains {len(frame)} images. The selected CNN misclassified "
        f"{len(errors)} images ({len(errors) / len(frame):.1%}).", "",
        "## Most frequent directional errors", "",
    ]
    text.extend(f"- {a} predicted as {b} in {count} images." for count, a, b in confused[:5])
    if not confused:
        text.append("No off-diagonal confusion counts were observed.")
    text += ["", "## Training imbalance and per-class performance", "",
             "| Class | Training support | Evaluation support | Precision | Recall | F1 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label in CLASSES:
        p = report.loc[label]
        text.append(f"| {label} | {counts.loc[label, 'train']} | {int(p['support'])} "
                    f"| {p['precision']:.3f} | {p['recall']:.3f} | {p['f1-score']:.3f} |")
    least, most = counts["train"].idxmin(), counts["train"].idxmax()
    text += [
        "", f"The training set has {counts.loc[most, 'train'] / counts.loc[least, 'train']:.2f} times "
        f"as many {most} images as {least} images. The table shows the observed performance by class. "
        "Class frequency is an observed characteristic. The data are insufficient to estimate its causal effect.", "",
        "## Scope and hypotheses", "",
        "TrashNet uses a limited collection of photographed objects. Performance on mixed waste, dirt, "
        "occlusion, outdoor backgrounds, and different cameras is unmeasured. The 'trash' label groups "
        "a range of objects. Reflections, transparency, and overlapping packaging shapes are hypotheses "
        "for individual errors and would require additional evidence. "
        "The duplicate heuristic addresses visually close copies and can miss the same object photographed "
        "from a different angle. Object identifiers are unavailable in the distribution.", "",
        "See predictions.csv, misclassified_predictions.csv, misclassified_examples.png, "
        "confusion_matrix.csv, and classification_report.csv alongside this file.", "",
    ]
    atomic_write(out / "error_analysis.md", lambda temp: temp.write_text("\n".join(text), encoding="utf-8"))


def evaluate(config, archive, holdout, frozen, out, mode, training_records):
    size = config["image_size"]
    x = load_images(archive, holdout, size)
    y = holdout["label_id"].to_numpy()
    split = "trashnet_test" if mode == "full" else "development_quick_holdout"
    top = frozen["selected_cnn"]
    start = time.perf_counter()
    hog = traditional_ml.features(archive, holdout, config["hog"])
    feature_ms = (time.perf_counter() - start) / len(y) * 1000
    rows = []
    for name, record in frozen["frozen_models"].items():
        artifact = ROOT / record["path"]
        is_cnn = artifact.suffix == ".keras"
        folder = out if name == top else out / "evaluation" / name
        if is_cnn:
            model = tf.keras.models.load_model(artifact, compile=False)
            probs, latency = infer(model, x, config["cnn_batch"])
            predicted = probs.argmax(axis=1)
            params = model.count_params()
            protocol = {"batch_size": config["cnn_batch"], "input": "pre-resized RGB arrays"}
        else:
            bundle = joblib.load(artifact)
            predicted, probs, latency = traditional_ml.infer(bundle, hog)
            params = None
            protocol = {"batch_size": len(y), "input": "precomputed HOG and RGB histogram vectors"}
        metrics, matrix, frame = export_evaluation(folder, y, predicted, CLASSES, holdout["path"], {
            "split": split, "model": name, "family": "CNN" if is_cnn else "traditional",
            "parameters": params, "training_seconds": training_records[name]["training_seconds"],
            "inference_ms_per_sample": latency, "inference_protocol": protocol,
            "feature_extraction_ms_per_sample": None if is_cnn else feature_ms,
        }, probs)
        rows.append({key: value for key, value in metrics.items() if key != "inference_protocol"})
        if name == top:
            errors = np.flatnonzero(y != predicted)
            errors = errors[np.argsort(probs[errors, predicted[errors]], kind="stable")][:20]
            gallery(x[errors], [f"{CLASSES[y[i]]} → {CLASSES[predicted[i]]}\n{probs[i, predicted[i]]:.1%}"
                               for i in errors], out / "misclassified_examples.png", f"TrashNet errors — {split}")
            analyze(out, matrix, frame, top, split)
    table = pd.DataFrame(rows).set_index("model")
    write_csv(out / "final_model_comparison.csv", table.reset_index())
    bars(table, out / "model_comparison.png", f"TrashNet CNN and traditional models — {split}", "macro_f1")
    write_json(out / "summary.json", {"selection": frozen, "comparison": rows})
    print(f"Question 2 {mode}: {top} accuracy {table.loc[top, 'accuracy']:.4f}, "
          f"macro F1 {table.loc[top, 'macro_f1']:.4f}", flush=True)
