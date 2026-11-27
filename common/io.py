import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
from urllib.request import urlopen
from shutil import copyfileobj

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def load_json(path):
    return json.loads(read_json(path))


def temporary(path):
    return path.with_name(f".{path.stem}.{uuid4().hex}.part{path.suffix}")


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = temporary(path)
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda temp: temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"))


def write_csv(path, frame):
    atomic_write(path, lambda temp: frame.to_csv(temp, index=False))


def download(url, path, checksum):
    path = Path(path)
    if path.is_file() and sha256(path) == checksum:
        return path

    def fetch(temp):
        with urlopen(url, timeout=60) as response, temp.open("wb") as stream:
            copyfileobj(response, stream)
        if sha256(temp) != checksum:
            raise ValueError(f"SHA-256 mismatch for {url}")

    atomic_write(path, fetch)
    return path


def study_paths(question, mode):
    results = ROOT / "results" / question / mode
    models = ROOT / "models" / question / mode
    results.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    return results, models
