from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

from common.io import load_json, sha256 as file_sha256, signature, write_csv, write_json
from common.reporting import gallery, plt, save_plot
from Question_2_CNN.download_dataset import CLASSES, PROJECT, SOURCE


def rgb(image):
    return ImageOps.exif_transpose(image).convert("RGB")


def resized(image, size):
    return np.asarray(rgb(image).resize((size, size), Image.Resampling.BILINEAR), dtype="uint8")


def read_image(path, size):
    with Image.open(path) as image:
        return resized(image, size)


def load_images(path, frame, size):
    with ZipFile(path) as archive:
        return np.stack([read_image(BytesIO(archive.read(name)), size) for name in frame["path"]])


def fingerprint(image):
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    code = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
    thumbnail = np.asarray(image.resize((24, 24), Image.Resampling.BILINEAR), dtype="float32") / 255
    pixels = sha256(f"{image.size}:".encode() + image.tobytes()).hexdigest()
    return code, thumbnail, pixels


def scan(path, near):
    rows, thumbs, codes, corrupt, pairs = [], [], [], [], []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            parts = PurePosixPath(name).parts
            if (len(parts) != 3 or parts[0] != "dataset-resized"
                    or PurePosixPath(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}):
                continue
            label = parts[1]
            if label not in CLASSES:
                raise ValueError(f"Unknown image class {label!r} in {name}")
            try:
                content = archive.read(name)
                with Image.open(BytesIO(content)) as original:
                    image = rgb(original)
                    code, thumb, pixels = fingerprint(image)
            except (OSError, ValueError) as error:
                corrupt.append({"path": name, "reason": str(error)})
                continue
            rows.append({"path": name, "label": label, "label_id": CLASSES.index(label),
                         "width": image.width, "height": image.height, "dhash": f"{code:016x}",
                         "bytes_sha256": sha256(content).hexdigest(), "pixel_sha256": pixels})
            codes.append(code)
            thumbs.append(thumb)
    if set(row["label"] for row in rows) != set(CLASSES):
        raise ValueError("TrashNet archive does not contain all six expected classes")

    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for i, first in enumerate(rows):
        for j in range(i):
            second = rows[j]
            exact = first["pixel_sha256"] == second["pixel_sha256"]
            distance = (codes[i] ^ codes[j]).bit_count()
            if not exact and distance > near["max_dhash_distance"]:
                continue
            difference = float(np.mean(np.abs(thumbs[i] - thumbs[j])))
            if not exact and difference > near["max_rgb_mean_difference"]:
                continue
            a, b = root(i), root(j)
            parents[max(a, b)] = min(a, b)
            pairs.append({"path_a": second["path"], "path_b": first["path"],
                          "kind": "exact_pixels" if exact else "near", "dhash_distance": distance,
                          "mean_rgb_pixel_difference": difference,
                          "label_conflict": first["label"] != second["label"]})
    labels = defaultdict(set)
    for i, row in enumerate(rows):
        row["group_id"] = rows[root(i)]["path"]
        labels[row["group_id"]].add(row["label"])
    exact_seen = set()
    for row in rows:
        digest = row["pixel_sha256"]
        if len(labels[row["group_id"]]) > 1:
            row["decision"] = "quarantined_conflict"
        elif digest in exact_seen:
            row["decision"] = "excluded_exact_duplicate"
        else:
            row["decision"] = "included"
        exact_seen.add(digest)
    return pd.DataFrame(rows), corrupt, pairs


def split_manifest(frame, seed, mode, train_limit=None):
    frame = frame.copy()
    included = frame.loc[frame["decision"] == "included"]
    groups = included.drop_duplicates("group_id").set_index("group_id")["label"]
    train, holdout = train_test_split(groups, test_size=0.30, stratify=groups, random_state=seed)
    validation, test = train_test_split(holdout, test_size=0.50, stratify=holdout, random_state=seed)
    partitions = {"train": train, "validation": validation, "test": test}
    if mode == "quick":
        development, shadow = train_test_split(train, test_size=0.15, stratify=train, random_state=seed)
        quick_train, quick_val = train_test_split(development, test_size=0.20,
                                                  stratify=development, random_state=seed)
        if train_limit is not None and len(quick_train) > train_limit:
            quick_train, _ = train_test_split(quick_train, train_size=train_limit,
                                             stratify=quick_train, random_state=seed)
        partitions = {"train": quick_train, "validation": quick_val, "quick_holdout": shadow}
    lookup = {group: split for split, members in partitions.items() for group in members.index}
    frame["split"] = frame["group_id"].map(lookup).fillna("unused")
    frame.loc[frame["decision"] != "included", "split"] = "excluded"
    used = frame.loc[frame["split"].isin(partitions)]
    for key in ("group_id", "pixel_sha256", "bytes_sha256", "path"):
        if (used.groupby(key)["split"].nunique() > 1).any():
            raise ValueError(f"Split leakage via {key}")
    if mode == "full" and len(used) != len(included):
        raise ValueError("Full split missed included images")
    for partition in partitions:
        if set(used.loc[used["split"] == partition, "label"]) != set(CLASSES):
            raise ValueError(f"Partition {partition} missed a class")
    return frame


def prepare(path, config, mode, out):
    cache = path.parent / "trashnet_audit.json"
    checksum = file_sha256(path)
    identity = signature([checksum, config["near_duplicate"], 1])
    saved = load_json(cache) if cache.is_file() else {}
    if saved.get("identity") != identity:
        print("Validating TrashNet images and duplicate groups", flush=True)
        frame, corrupt, pairs = scan(path, config["near_duplicate"])
        saved = {"identity": identity, "rows": frame.to_dict("records"), "corrupt": corrupt, "pairs": pairs}
        write_json(cache, saved)
    frame = pd.DataFrame(saved["rows"])
    manifest = split_manifest(frame, config["split_seed"], mode, config[mode]["cnn_train_limit"])
    write_csv(out / "dataset_split_manifest.csv", manifest)
    write_csv(out / "duplicate_pairs.csv", pd.DataFrame(saved["pairs"], columns=[
        "path_a", "path_b", "kind", "dhash_distance", "mean_rgb_pixel_difference", "label_conflict"]))
    write_csv(out / "corrupted_images.csv", pd.DataFrame(saved["corrupt"], columns=["path", "reason"]))
    write_json(out / "dataset_source.json", {
        "project": PROJECT, "download_url": SOURCE, "archive_sha256": checksum,
        "citation": "Gary Thung and Mindy Yang, Classification of Trash for Recyclability Status, Stanford CS229, 2016.",
        "repository_license": "MIT", "license_url": PROJECT + "/blob/master/LICENSE",
        "dataset_distribution": "author-published dataset-resized.zip",
        "classroom_dataset_history": "Pending student confirmation",
        "decoded_images": len(frame), "corrupted_images": len(saved["corrupt"]),
        "exact_pairs": sum(pair["kind"] == "exact_pixels" for pair in saved["pairs"]),
        "near_pairs": sum(pair["kind"] == "near" for pair in saved["pairs"]),
        "exact_duplicates_removed": int((frame["decision"] == "excluded_exact_duplicate").sum()),
        "conflicting_group_images_quarantined": int((frame["decision"] == "quarantined_conflict").sum()),
        "near_duplicate_thresholds": config["near_duplicate"], "split_seed": config["split_seed"],
        "full_group_targets": {"train": 0.70, "validation": 0.15, "test": 0.15},
    })
    counts = pd.crosstab(manifest["label"], manifest["split"]).reindex(CLASSES, fill_value=0)
    counts.insert(0, "original_valid", frame["label"].value_counts())
    write_csv(out / "dataset_statistics.csv", counts.reset_index())
    visible = [column for column in ("train", "validation", "test", "quick_holdout") if column in counts]
    axis = counts[visible].plot.bar(figsize=(9, 4), rot=0)
    axis.set(title=f"TrashNet class counts — {mode}", ylabel="Images", xlabel="Category")
    save_plot(axis.figure, out / "class_distribution.png")
    examples = manifest[manifest["split"] == "train"].drop_duplicates("label")
    gallery(load_images(path, examples, config["image_size"]), examples["label"].tolist(),
            out / "dataset_samples.png", "Training images after RGB resize", cols=6)
    return manifest
