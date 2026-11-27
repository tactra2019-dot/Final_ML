import argparse
import json

import numpy as np

from common.io import ROOT, load_json, sha256
from Question_2_CNN.preprocessing import read_image


def predict(image, model, classes, size):
    probabilities = np.asarray(model(read_image(image, size)[None], training=False))[0]
    if probabilities.shape != (len(classes),) or not np.isfinite(probabilities).all():
        raise ValueError("Model output does not match valid class probabilities")
    order = np.argsort(-probabilities, kind="stable")
    return {
        "category": classes[order[0]], "confidence": float(probabilities[order[0]]),
        "probabilities": {label: float(probability) for label, probability in zip(classes, probabilities)},
        "top_3": [{"category": classes[index], "probability": float(probabilities[index])} for index in order[:3]],
    }


def main():
    parser = argparse.ArgumentParser(description="Classify one waste image with the validation-selected CNN")
    parser.add_argument("--image", required=True)
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    args = parser.parse_args()
    import tensorflow as tf

    selection = ROOT / "results" / "question2" / args.mode / "selection.json"
    if not selection.is_file():
        parser.error(f"Missing frozen selection. Run python run_all.py --question 2 --mode {args.mode}")
    frozen = load_json(selection)
    record = frozen["frozen_models"][frozen["selected_cnn"]]
    path = ROOT / record["path"]
    if sha256(path) != record["sha256"]:
        parser.error("Model checksum differs from the frozen selection")
    model = tf.keras.models.load_model(path, compile=False)
    info = frozen["preprocessing"]
    print(json.dumps(predict(args.image, model, info["classes"], info["image_size"]), indent=2))


if __name__ == "__main__":
    main()
