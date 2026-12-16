"""Verify the Avito archive and atomically install its five known members."""
import argparse
import hashlib
from pathlib import Path
import os
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "2cce2d3672be5735bd575e517706a41bd1c4a0e5db941bdfbc18a5268765289c"
MEMBERS = ("README.md", "catalog.parquet", "history.parquet", "requests.parquet",
           "requests_extra.parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path,
                        default=Path.home() / "Downloads" / "public_dataset.zip")
    archive = parser.parse_args().archive.expanduser()
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise SystemExit("SHA-256 архива отличается от опубликованной в README.")
        source.seek(0)
        with zipfile.ZipFile(source) as bundle, tempfile.TemporaryDirectory(dir=ROOT) as temp:
            if sorted(bundle.namelist()) != sorted(MEMBERS):
                raise SystemExit("Неожиданный состав ZIP.")
            for name in MEMBERS:
                with bundle.open(name) as member, (Path(temp) / name).open("wb") as target:
                    shutil.copyfileobj(member, target, 4 * 1024 * 1024)
            dest = ROOT / "data"
            dest.mkdir(exist_ok=True)
            for name in MEMBERS:
                os.replace(Path(temp) / name, dest / name)
    print(f"SHA-256 и CRC проверены, файлы в {dest}")


if __name__ == "__main__":
    main()
