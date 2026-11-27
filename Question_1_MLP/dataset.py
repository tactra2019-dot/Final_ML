import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common.io import ROOT, download, sha256, write_csv, write_json
from common.reporting import gallery


SOURCE = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
CHECKSUM = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
CLASSES = [str(digit) for digit in range(10)]


def source():
    return download(SOURCE, ROOT / "data" / "mnist.npz", CHECKSUM)


def load_partition(path, official_test=False):
    expected = 10000 if official_test else 60000
    suffix = "test" if official_test else "train"
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive[f"x_{suffix}"], archive[f"y_{suffix}"]
    if x.shape != (expected, 28, 28) or x.dtype != np.uint8 or y.shape != (expected,):
        raise ValueError(f"Invalid MNIST {suffix} array shape or dtype")
    if not np.issubdtype(y.dtype, np.integer) or not np.array_equal(np.unique(y), np.arange(10)):
        raise ValueError(f"Invalid MNIST {suffix} labels")
    return x, y.astype("int32")


def split_indices(y, validation_size, seed):
    train, val = train_test_split(np.arange(len(y)), test_size=validation_size,
                                  stratify=y, random_state=seed)
    if np.intersect1d(train, val).size or len(train) + len(val) != len(y):
        raise ValueError("Invalid MNIST split")
    return train, val


def stratified_subset(indices, y, size, seed):
    if size is None or size >= len(indices):
        return indices
    sample, _ = train_test_split(indices, train_size=size, stratify=y[indices], random_state=seed)
    return sample


def flatten(images):
    return images.reshape(-1, 784).astype("float32") / 255


def prepare(path, config, mode, out):
    x, y = load_partition(path)
    seed = config["split_seed"]
    train, validation = split_indices(y, config["mnist_validation"], seed)
    shadow = np.array([], dtype=int)
    if mode == "quick":
        train, shadow = train_test_split(train, test_size=600, stratify=y[train], random_state=seed)
        validation = stratified_subset(validation, y, 1000, seed)
    parameters = config[mode]
    train = stratified_subset(train, y, parameters["mlp_train_limit"], seed)
    regularization = stratified_subset(train, y, parameters["mlp_regularization_limit"], seed)
    splits = {"train": train, "regularization_train": regularization,
              "validation": validation, "quick_holdout": shadow}
    rows = [{"partition": name, "official_train_index": int(i), "label": int(y[i])}
            for name, indices in splits.items() for i in indices]
    write_csv(out / "dataset_split_manifest.csv", pd.DataFrame(rows))
    counts = [{"partition": name, "label": k, "count": int(np.count_nonzero(y[ix] == k))}
              for name, ix in splits.items() if len(ix) for k in range(10)]
    write_csv(out / "dataset_statistics.csv", pd.DataFrame(counts))
    write_json(out / "dataset_source.json", {"url": SOURCE, "sha256": sha256(path),
               "source_shape": list(x.shape), "model_features": 784, "pixel_range": [0, 1],
               "split_seed": seed, "regularization_subset_nested_in_train": True})
    sample = [train[np.flatnonzero(y[train] == digit)[0]] for digit in range(10)]
    gallery(x[sample], [f"Digit {y[i]}" for i in sample], out / "dataset_samples.png", "MNIST training samples")
    return x, y, splits
