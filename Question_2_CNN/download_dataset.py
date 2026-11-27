from urllib.error import URLError
from zipfile import ZipFile

from common.io import ROOT, download, sha256

PROJECT = "https://github.com/garythung/trashnet"
SOURCE = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
CHECKSUM = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"
ARCHIVE = ROOT / "data" / "trashnet.zip"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def source():
    try:
        return download(SOURCE, ARCHIVE, CHECKSUM)
    except (URLError, TimeoutError, ValueError) as error:
        raise OSError(f"Get the authors' archive from {SOURCE} and place it at {ARCHIVE} "
                      f"with SHA-256 {CHECKSUM}.") from error


def main():
    path = source()
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.startswith("dataset-resized/")]
    print(f"{path}\nSHA-256 {sha256(path)}\nArchive entries under dataset-resized: {len(names)}")


if __name__ == "__main__":
    main()
