import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys

from common.io import ROOT, load_json, write_json


def configure():
    config = load_json(ROOT / "configs" / "experiments.json")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(config["threads"])
    tf.config.threading.set_inter_op_parallelism_threads(2)
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.experimental.enable_op_determinism()
    return config


def record_environment(path, config):
    import psutil
    import tensorflow as tf

    gpu = None
    if shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                text=True, timeout=8).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    write_json(path, {
        "platform": platform.platform(), "python": sys.version, "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False), "logical_cores": os.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total, "available_ram_bytes": psutil.virtual_memory().available,
        "workspace_free_bytes": shutil.disk_usage(ROOT).free, "nvidia_smi": gpu,
        "tensorflow_devices": [str(device) for device in tf.config.list_physical_devices()],
        "deterministic_ops": True, "tensorflow_intra_op_threads": config["threads"],
        "tensorflow_inter_op_threads": 2,
        "versions": {name: importlib.metadata.version(name) for name in (
            "tensorflow", "keras", "numpy", "scipy", "scikit-learn", "scikit-image",
            "pandas", "matplotlib", "pillow", "joblib", "pytest", "psutil")},
    })
