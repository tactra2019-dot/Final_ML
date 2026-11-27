import numpy as np
import tensorflow as tf

from common.io import signature, study_paths, write_json
from common.reporting import gallery
from common.runtime import record_environment
from common.training import freeze
from Question_2_CNN import experiments, traditional_ml
from Question_2_CNN.cnn_models import augmentation
from Question_2_CNN.download_dataset import CHECKSUM, CLASSES, source
from Question_2_CNN.evaluation import evaluate
from Question_2_CNN.preprocessing import load_images, prepare


def preprocessing_examples(images, training_manifest, config, seed, out):
    tf.keras.utils.set_random_seed(seed)
    representatives = training_manifest.reset_index(drop=True).drop_duplicates("label")
    samples = images[representatives.index]
    transformed = augmentation(config, seed)(samples, training=True).numpy()
    augmented = np.rint(np.clip(transformed, 0, 255)).astype("uint8")
    gallery(np.concatenate([samples, augmented]),
            [f"{stage} · {label}" for stage in ("Resized RGB", "Augmented")
             for label in representatives["label"]],
            out / "preprocessing_examples.png", "Training preprocessing and augmentation", cols=len(samples))


def run(mode, config):
    out, models = study_paths("question2", mode)
    record_environment(out / "environment.json", config)
    write_json(out / "configuration.json", {"mode": mode, **config})
    archive = source()
    manifest = prepare(archive, config, mode, out)
    train = manifest[manifest["split"] == "train"]
    validation = manifest[manifest["split"] == "validation"]
    split_signature = signature([CHECKSUM, train["path"].tolist(), validation["path"].tolist()])
    training, development = [(load_images(archive, part, config["image_size"]), part["label_id"].to_numpy())
                             for part in (train, validation)]
    seed = config[mode]["cnn_seeds"][0]
    preprocessing_examples(training[0], train, config, seed, out)
    base = experiments.candidates(config, mode, {name: name for name in experiments.ARCHITECTURES},
                                 training, development, out, models, split_signature)
    selected, _ = experiments.summarize(base, out, "cnn", mode)
    improved = experiments.improvements(config, mode, selected, base, training, development,
                                        out, models, split_signature)
    best, _ = experiments.summarize(improved, out, "improvement", mode)
    ml = traditional_ml.run_baselines(config, mode, archive, train, validation, out, models, split_signature)
    finalists = {name: (row, path) for (name, run_seed), (row, path, _) in {**base, **improved}.items()
                 if run_seed == seed}
    finalists.update(ml)
    frozen = freeze(out / "selection.json", {
        "mode": mode, "selected_architecture": selected, "selected_cnn": best,
        "representative_seed": seed, "seed_policy": "first configured seed fixed before validation",
        "cnn_ranking": "mean validation macro F1 descending, then cross-entropy ascending",
        "traditional_ranking": "validation macro F1 descending, then accuracy descending",
        "holdout_policy": "evaluate frozen representatives of all three architectures, both augmentation "
                          "variants, and both validation-selected traditional models",
        "models": {name: path for name, (_, path) in finalists.items()},
        "preprocessing": {"classes": CLASSES, "image_size": config["image_size"],
                          "resize": "Pillow bilinear RGB with EXIF orientation",
                          "normalization": "Rescaling in saved CNN", "hog": config["hog"]},
    })
    holdout = manifest[manifest["split"] == ("test" if mode == "full" else "quick_holdout")]
    evaluate(config, archive, holdout, frozen, out, mode, {name: row for name, (row, _) in finalists.items()})
