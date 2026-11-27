import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common.io import atomic_write, write_csv
from common.reporting import scores
from common.training import commit_run, completed
from Question_2_CNN.download_dataset import CLASSES
from Question_2_CNN.preprocessing import load_images


def features(archive, partition, parameters):
    images = load_images(archive, partition, parameters["image_size"])
    return features_from_images(images, parameters)


def features_from_images(images, parameters):
    vectors = []
    for image in images:
        shape = hog(rgb2gray(image), orientations=parameters["orientations"],
                    pixels_per_cell=tuple(parameters["pixels_per_cell"]),
                    cells_per_block=tuple(parameters["cells_per_block"]), block_norm="L2-Hys")
        color = [np.histogram(image[:, :, channel], bins=16, range=(0, 256))[0] / image[:, :, channel].size
                 for channel in range(3)]
        vectors.append(np.concatenate([shape, *color]))
    return np.asarray(vectors, dtype="float32")


def pipeline(method, setting, trees, seed):
    if method == "svm":
        return Pipeline([("scale", StandardScaler()), ("classifier", SVC(C=setting, gamma="scale"))])
    if method == "random_forest":
        return Pipeline([("classifier", RandomForestClassifier(
            n_estimators=trees, min_samples_leaf=setting, random_state=seed, n_jobs=4))])
    raise ValueError(f"Unknown traditional model {method}")


def run_baselines(config, mode, archive, train, validation, out, models, split_signature):
    seed = config[mode]["cnn_seeds"][0]
    hog_settings = config["hog"]
    start = time.perf_counter()
    train_x, val_x = (features(archive, part, hog_settings) for part in (train, validation))
    feature_seconds = time.perf_counter() - start
    train_y, val_y = train["label_id"].to_numpy(), validation["label_id"].to_numpy()
    rows, chosen = [], {}
    for method, values in (("svm", config["svm_c"]), ("random_forest", config["forest_min_leaf"])):
        candidates = []
        for setting in values:
            name = f"{method}_{setting}"
            artifact = models / f"{name}.joblib"
            record = out / "runs" / f"{name}.json"
            identity = {"data": split_signature, "method": method, "setting": setting, "hog": hog_settings,
                        "trees": config["forest_trees"], "seed": seed, "sklearn": sklearn.__version__,
                        "color_bins_per_channel": 16, "implementation": 1}
            metrics = completed(record, identity, [artifact])
            if metrics is None:
                print(f"Training {name}", flush=True)
                classifier = pipeline(method, setting, config["forest_trees"], seed)
                start = time.perf_counter()
                classifier.fit(train_x, train_y)
                elapsed = time.perf_counter() - start
                metrics = {"model": method, "setting": setting, "seed": seed,
                           "training_seconds": elapsed, "feature_dimensions": train_x.shape[1]}
                for label, x, y in (("train", train_x, train_y), ("validation", val_x, val_y)):
                    metrics.update({f"{label}_{key}": value for key, value in scores(y, classifier.predict(x), CLASSES).items()})
                metrics["generalization_gap"] = metrics["train_accuracy"] - metrics["validation_accuracy"]
                atomic_write(artifact, lambda temp: joblib.dump(
                    {"pipeline": classifier, "hog": hog_settings, "classes": CLASSES}, temp, compress=3))
                commit_run(record, identity, [artifact], metrics)
            else:
                print(f"Resumed {name}", flush=True)
            candidates.append((metrics, artifact))
        best = max(candidates, key=lambda item: (item[0]["validation_macro_f1"], item[0]["validation_accuracy"]))
        chosen[method] = best
        rows.extend({**metrics, "selected": path == best[1],
                     "shared_feature_extraction_seconds": feature_seconds} for metrics, path in candidates)
    write_csv(out / "traditional_ml_comparison.csv", pd.DataFrame(rows))
    return chosen


def infer(artifact, feature_vectors):
    model = artifact["pipeline"]
    model.predict(feature_vectors[:1])
    start = time.perf_counter()
    prediction = model.predict(feature_vectors)
    probabilities = model.predict_proba(feature_vectors) if hasattr(model, "predict_proba") else None
    return prediction, probabilities, (time.perf_counter() - start) / len(prediction) * 1000
