from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .holdout import HOUR_US, open_snapshot


@contextmanager
def snapshot_database(data_dir: Path, output: Path, cutoff_hour: int):
    """Подготовить базу на заданный час и заменить предыдущую после успешной сборки."""
    cutoff_us = cutoff_hour * HOUR_US
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        new_file = Path(tmp) / "snapshot.duckdb"
        with duckdb.connect(str(new_file), config={
            "threads": 4, "memory_limit": "2GB", "preserve_insertion_order": False,
        }) as db:
            open_snapshot(db, data_dir, cutoff_us)
            yield db, cutoff_us
            db.execute("DROP VIEW history")
            if cutoff_hour == 0:
                db.execute("DROP VIEW catalog")
        new_file.replace(output)
