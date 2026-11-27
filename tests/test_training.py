import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from common.io import load_json
from common.reporting import export_evaluation, scores
from common.training import completed, keras_run
from Question_1_MLP.models import compile_model, mlp
from Question_2_CNN.cnn_models import cnn
from Question_2_CNN.download_dataset import CLASSES
from Question_2_CNN.predict import predict
from Question_2_CNN.traditional_ml import features_from_images, pipeline


def test_mlp_shapes_l1_l2_and_dropout(config):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(17)
    x = np.ones((4, 784), dtype="float32")
    for label in ("baseline", "l1", "l2", "dropout", "early_stopping"):
        model = mlp(config, label)
        result = model(x, training=False).numpy()
        assert result.shape == (4, 10)
        np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)
        assert bool(model.losses) == (label in {"l1", "l2"})
        if label == "dropout":
            np.testing.assert_array_equal(result, model(x, training=False).numpy())
            assert not np.allclose(result, model(x, training=True).numpy())


@pytest.mark.parametrize("architecture", ["basic", "deep", "regularized"])
def test_cnn_shapes_and_augmentation_disabled_in_evaluation(config, architecture):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(17)
    x = np.random.default_rng(17).integers(0, 256, (2, 32, 32, 3), dtype=np.uint8)
    settings = {**config, "image_size": 32}
    no_aug = cnn(settings, architecture, 17)
    augmented = cnn(settings, architecture, 17, augment=True)
    result = no_aug(x, training=False).numpy()
    assert result.shape == (2, 6)
    np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(result, augmented(x, training=False).numpy(), atol=1e-6)
    assert not np.allclose(result, augmented(x, training=True).numpy())


def test_checkpoint_history_model_reload_and_resume(tmp_path, config):
    import tensorflow as tf

    rng = np.random.default_rng(17)
    x = rng.random((32, 784), dtype=np.float32)
    y = np.arange(32, dtype=np.int32) % 10
    train, val = (x[:20], y[:20]), (x[20:], y[20:])
    results, models = tmp_path / "results", tmp_path / "models"
    models.mkdir()
    settings = {"epochs": 2, "batch": 8, "data_signature": "test", "patience": 1}
    classes = [str(i) for i in range(10)]
    args = ("smoke", 17, lambda: compile_model(mlp(config), "adam", {"learning_rate": 0.001}),
            train, val, classes, results, models, settings)
    metrics, artifact, history = keras_run(*args, patience=1)
    assert metrics["best_epoch"] == pd.read_csv(history)["val_loss"].idxmin() + 1
    restored = tf.keras.models.load_model(artifact, compile=False)
    p = restored(val[0], training=False).numpy()
    assert scores(val[1], p.argmax(axis=1), classes)["accuracy"] == metrics["validation_accuracy"]
    before = artifact.stat().st_mtime_ns
    assert keras_run(*args, patience=1)[0] == metrics
    assert artifact.stat().st_mtime_ns == before
    state = results / "runs" / "smoke_seed17.json"
    saved_identity = load_json(state)["settings"]
    history.write_text("damaged", encoding="utf-8")
    assert completed(state, saved_identity, [history, artifact]) is None


def test_predict_save_load_and_cnn_train_batch(tmp_path, config):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(17)
    size = 32
    x = np.random.default_rng(17).integers(0, 256, (6, size, size, 3), dtype=np.uint8)
    model = cnn({**config, "image_size": size}, "basic", 17, augment=True)
    scores_array = model.train_on_batch(x, np.arange(6))
    assert np.isfinite(scores_array).all()
    image, artifact = tmp_path / "sample.png", tmp_path / "cnn.keras"
    Image.fromarray(x[0]).save(image)
    model.save(artifact)
    restored = tf.keras.models.load_model(artifact, compile=False)
    result = predict(image, restored, CLASSES, size)
    assert result == predict(image, model, CLASSES, size)
    assert result["category"] == result["top_3"][0]["category"]
    assert len(result["top_3"]) == 3
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["svm", "random_forest"])
def test_traditional_training_test_scaler_and_joblib(method, tmp_path, config):
    x = features_from_images(
        np.random.default_rng(17).integers(0, 256, (20, 96, 96, 3), dtype=np.uint8), config["hog"])
    y = np.arange(20) % 2
    assert x.shape == (20, 1812)
    model = pipeline(method, 1, 5, 17)
    model.fit(x[:15], y[:15])
    if method == "svm":
        np.testing.assert_allclose(model["scale"].mean_, x[:15].astype("float64").mean(axis=0))
    path = tmp_path / "classifier.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(x[15:]), model.predict(x[15:]))


def test_metrics_and_result_exports(tmp_path):
    y = np.array([0, 0, 1, 1])
    p = np.array([[0.9, 0.1], [0.7, 0.3], [0.6, 0.4], [0.1, 0.9]])
    metrics, matrix, frame = export_evaluation(tmp_path, y, p.argmax(axis=1), ["a", "b"], range(4),
                                               {"split": "test_fixture"}, p)
    assert metrics["accuracy"] == 0.75
    assert metrics["macro_precision"] == pytest.approx(5 / 6)
    assert metrics["macro_recall"] == 0.75
    assert metrics["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert metrics["cross_entropy"] == pytest.approx(-np.log([0.9, 0.7, 0.4, 0.9]).mean())
    np.testing.assert_array_equal(matrix, [[2, 0], [1, 1]])
    assert len(frame) == 4
    assert {item.name for item in tmp_path.iterdir()} == {
        "test_metrics.json", "classification_report.csv", "confusion_matrix.csv",
        "confusion_matrix.png", "predictions.csv"}
