"""Подготовить данные Авито из локального ZIP или приватного релиза GitHub."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPO = "spicy-apricot/avito-i2i-recsys"
TAG = "dataset-v1"
ZIP_NAME = "public_dataset.zip"
ZIP_SHA256 = "2cce2d3672be5735bd575e517706a41bd1c4a0e5db941bdfbc18a5268765289c"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def data_ready():
    checksums = Path(__file__).with_name("data.sha256").read_text().splitlines()
    for line in checksums:
        expected, name = line.split()
        path = DATA / name
        if not path.is_file() or sha256(path) != expected:
            return False
    return True


def download_archive(directory):
    if not shutil.which("gh"):
        raise SystemExit("Для скачивания нужен GitHub CLI (gh). Можно также указать локальный ZIP.")
    print(f"Скачиваю {ZIP_NAME} из релиза {TAG}…", flush=True)
    command = ["gh", "release", "download", TAG, "--repo", REPO,
               "--pattern", ZIP_NAME, "--dir", str(directory)]
    if subprocess.run(command).returncode:
        raise SystemExit("Скачивание не удалось. Проверьте подключение и доступ через gh auth status.")
    return directory / ZIP_NAME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path,
                        default=Path.home() / "Downloads" / ZIP_NAME)
    archive = parser.parse_args().archive.expanduser()
    if data_ready():
        print("Файлы в data/ проверены и готовы.")
        return

    DATA.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as temporary:
        staging = Path(temporary)
        if not archive.is_file():
            archive = download_archive(staging)
        if sha256(archive) != ZIP_SHA256:
            raise SystemExit(f"SHA-256 архива {archive.name} отличается от ожидаемой.")

        # Байты архива проверены. Переносим файлы в data/ после полной распаковки.
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(staging)
            for name in bundle.namelist():
                (staging / name).replace(DATA / name)
    print("В data/ готовы четыре таблицы Parquet и README Авито.")


if __name__ == "__main__":
    main()
