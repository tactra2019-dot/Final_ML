from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from Question_1_MLP.dataset import flatten, load_partition, source, split_indices
from Question_2_CNN.download_dataset import CLASSES, source as trashnet_source
from Question_2_CNN.preprocessing import load_images, scan, split_manifest


def test_official_mnist_data_and_deterministic_stratification(config):
    x, y = load_partition(source())
    train, val = split_indices(y, config["mnist_validation"], config["split_seed"])
    assert len(train) == 54000 and len(val) == 6000
    assert set(train).isdisjoint(val)
    assert np.bincount(y[val]).min() > 0
    np.testing.assert_array_equal(train, split_indices(y, 6000, config["split_seed"])[0])
    item = flatten(x[val[:3]])
    assert item.shape == (3, 784) and item.dtype == np.float32 and item.min() >= 0 and item.max() <= 1


def test_trashnet_real_archive_rgb_and_alphabetical_label_mapping():
    archive = trashnet_source()
    with ZipFile(archive) as source_zip:
        items = source_zip.namelist()
    found = [next(name for name in items if name.startswith(f"dataset-resized/{label}/") and name.endswith(".jpg"))
             for label in CLASSES]
    x = load_images(archive, pd.DataFrame({"path": found}), 128)
    assert x.shape == (6, 128, 128, 3) and x.dtype == np.uint8
    assert all(np.ptp(x[i]) > 0 for i in range(6))


def test_duplicate_quarantine_and_corrupt_image(tmp_path, config):
    path = tmp_path / "audit.zip"
    with ZipFile(path, "w") as archive:
        for i, label in enumerate(CLASSES):
            png = BytesIO()
            Image.fromarray(np.full((32, 32, 3), i * 40, dtype=np.uint8)).save(png, format="PNG")
            archive.writestr(f"dataset-resized/{label}/original.png", png.getvalue())
            if i == 0:
                archive.writestr(f"dataset-resized/{label}/repeat.png", png.getvalue())
            if i == 1:
                archive.writestr("dataset-resized/metal/conflict.png", png.getvalue())
        archive.writestr("dataset-resized/paper/corrupt.png", b"invalid image")
    manifest, bad, pairs = scan(path, config["near_duplicate"])
    assert len(bad) == 1
    assert len(pairs) == 2
    assert (manifest["decision"] == "excluded_exact_duplicate").sum() == 1
    assert (manifest["decision"] == "quarantined_conflict").sum() == 2


def test_groups_stratification_and_quick_holdout_isolation(config):
    rows = []
    for label in CLASSES:
        for i in range(50):
            group = f"{label}{i}"
            for view in range(2):
                path = f"{group}_{view}"
                rows.append({"label": label, "group_id": group, "path": path,
                             "decision": "included", "pixel_sha256": path, "bytes_sha256": path})
    source = pd.DataFrame(rows)
    full = split_manifest(source, config["split_seed"], "full")
    quick = split_manifest(source, config["split_seed"], "quick", 80)
    pd.testing.assert_frame_equal(full, split_manifest(source, config["split_seed"], "full"))
    assert full.groupby("group_id")["split"].nunique().max() == 1
    assert set(full[full["split"] == "test"]["path"]).isdisjoint(
        quick[quick["split"] != "unused"]["path"])
    assert 0.67 < (full["split"] == "train").mean() < 0.73
