import hashlib
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from common.io import ROOT, atomic_write, load_json, sha256, signature, write_csv, write_json
from common.reporting import scores


def dataset(x, y, batch, shuffle_seed=None):
    values = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle_seed is not None:
        values = values.shuffle(len(y), seed=shuffle_seed, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return values.batch(batch).with_options(options).prefetch(1)


def infer(model, x, batch=128):
    model(x[:min(batch, len(x))], training=False).numpy()
    start = time.perf_counter()
    probabilities = np.concatenate([
        model(x[i:i + batch], training=False).numpy() for i in range(0, len(x), batch)
    ])
    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite model probabilities")
    return probabilities, (time.perf_counter() - start) / len(x) * 1000


def weight_digest(weights):
    digest = hashlib.sha256()
    for weight in weights:
        digest.update(np.ascontiguousarray(weight).tobytes())
    return digest.hexdigest()


def completed(record, identity, files):
    if not record.is_file() or not all(path.is_file() for path in files):
        return None
    try:
        previous = load_json(record)
        if (previous["signature"] == signature(identity)
                and previous["files"] == [sha256(path) for path in files]):
            return previous["metrics"]
    except (OSError, ValueError, KeyError):
        pass
    return None


def commit_run(record, identity, files, metrics):
    write_json(record, {"signature": signature(identity), "settings": identity,
                        "files": [sha256(path) for path in files], "metrics": metrics})


class EpochMonitor(tf.keras.callbacks.Callback):
    def __init__(self, run_name, batch_interval=0):
        super().__init__()
        self.run_name = run_name
        self.batch_interval = batch_interval
        self.rates = []

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch + 1
        self.rates.append(float(self.model.optimizer.learning_rate.numpy()))

    def on_train_batch_end(self, batch, logs=None):
        loss = logs["loss"]
        if not np.isfinite(loss):
            raise ValueError(f"{self.run_name}: nonfinite batch loss")
        if self.batch_interval and (batch + 1) % self.batch_interval == 0:
            print(f"  {self.run_name} epoch {self.epoch} batch {batch + 1}", flush=True)

    def on_epoch_end(self, epoch, logs=None):
        if not all(np.isfinite(value) for value in logs.values()):
            raise ValueError(f"{self.run_name}: nonfinite epoch metrics")
        print(f"  {self.run_name} {epoch + 1:02d}: "
              f"val loss {logs['val_loss']:.4f}, accuracy {logs['val_accuracy']:.4f}", flush=True)


def keras_run(name, seed, build, train, validation, classes, results, models, settings,
              initial_weights=None, patience=None, schedule=None):
    run_name = f"{name}_seed{seed}"
    history_path = results / "histories" / f"{run_name}.csv"
    model_path = models / f"{run_name}.keras"
    record = results / "runs" / f"{run_name}.json"
    files = [history_path, model_path]
    identity = {"name": name, "seed": seed, "tensorflow": tf.__version__, "keras": tf.keras.__version__,
                "implementation": 1, **settings}
    saved = completed(record, identity, files)
    if saved is not None:
        print(f"Resumed {run_name}", flush=True)
        return saved, model_path, history_path

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = build()
    if initial_weights is not None:
        model.set_weights(initial_weights)
    initial_digest = weight_digest(model.get_weights())
    work = models / f".{run_name}.checkpoint.weights.h5"
    work.unlink(missing_ok=True)
    monitor = EpochMonitor(run_name)
    # Keras treats braces in checkpoint paths as epoch or metric placeholders.
    checkpoint_path = str(work).replace("{", "{{").replace("}", "}}")
    callbacks = [
        monitor,
        tf.keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_loss", mode="min",
                                           save_best_only=True, save_weights_only=True),
    ]
    if patience is not None:
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=patience, restore_best_weights=True))
    if schedule:
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", **schedule))
    batch = settings["batch"]
    print(f"Training {run_name}", flush=True)
    try:
        start = time.perf_counter()
        fit = model.fit(dataset(*train, batch, shuffle_seed=seed), validation_data=dataset(*validation, batch),
                        epochs=settings["epochs"], callbacks=callbacks, verbose=0, shuffle=False)
        seconds = time.perf_counter() - start
        history = pd.DataFrame(fit.history)
        history["learning_rate"] = monitor.rates
        history.insert(0, "epoch", np.arange(1, len(history) + 1))
        best = history.loc[history["val_loss"].idxmin()]
        model.load_weights(work)
        atomic_write(model_path, lambda temp: model.save(temp))
        training_probs, _ = infer(model, train[0], batch)
        validation_probs, _ = infer(model, validation[0], batch)
        train_scores = scores(train[1], training_probs.argmax(axis=1), classes, training_probs)
        val_scores = scores(validation[1], validation_probs.argmax(axis=1), classes, validation_probs)
        metrics = {
            "model": name, "seed": seed, "parameters": model.count_params(), "training_seconds": seconds,
            "training_device": "GPU" if tf.config.list_logical_devices("GPU") else "CPU",
            "best_epoch": int(best["epoch"]), "epochs_trained": len(history),
            "train_loss": float(best["loss"]), "validation_loss": float(best["val_loss"]),
            "last_train_loss": float(history.iloc[-1]["loss"]),
            "last_validation_loss": float(history.iloc[-1]["val_loss"]),
            "last_train_accuracy": float(history.iloc[-1]["accuracy"]),
            "last_validation_accuracy": float(history.iloc[-1]["val_accuracy"]),
            "generalization_gap": train_scores["accuracy"] - val_scores["accuracy"],
            "last_generalization_gap": float(history.iloc[-1]["accuracy"] - history.iloc[-1]["val_accuracy"]),
            "initial_weights_sha256": initial_digest,
            **{f"train_{key}": value for key, value in train_scores.items()},
            **{f"validation_{key}": value for key, value in val_scores.items()},
        }
        write_csv(history_path, history)
        commit_run(record, identity, files, metrics)
        return metrics, model_path, history_path
    finally:
        work.unlink(missing_ok=True)


def freeze(path, selection):
    """Persist the validation decision and exact model artifacts before opening the holdout."""
    models = selection.pop("models")
    for key, model_path in models.items():
        selection.setdefault("frozen_models", {})[key] = {
            "path": model_path.relative_to(ROOT).as_posix(), "sha256": sha256(model_path),
        }
    write_json(path, selection)
    frozen = load_json(path)
    for model in frozen["frozen_models"].values():
        if sha256(ROOT / model["path"]) != model["sha256"]:
            raise ValueError("Frozen model checksum changed")
    return frozen
