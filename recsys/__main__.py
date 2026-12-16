import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .baseline import FavoritesThenPopular
from .dataset import Dataset
from .recent_views import FavoritesViewsPopular


ROOT = Path(__file__).resolve().parents[1]


def write_answers(dataset, policy, output_dir):
    policy.prepare(dataset)
    with (
        (output_dir / "answer.csv").open("w", encoding="utf-8", newline="") as small,
        (output_dir / "answer_extra.csv").open("w", encoding="utf-8", newline="") as large,
    ):
        primary = csv.writer(small, lineterminator="\n")
        extra = csv.writer(large, lineterminator="\n")
        for writer in (primary, extra):
            writer.writerow(("request_id", "item_ids"))
        for request, in_primary in dataset.requests():
            prediction = policy.predict(request, dataset)
            row = (request.request_id, " ".join(map(str, prediction.items)))
            extra.writerow(row)
            if in_primary:
                primary.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="store_true", help="Добавить недавние просмотры")
    args = parser.parse_args()
    work_dir = ROOT / "work"
    work_dir.mkdir(exist_ok=True)
    policy = FavoritesViewsPopular() if args.views else FavoritesThenPopular()
    output_dir = work_dir / "views" if args.views else ROOT
    output_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work_dir) as directory:
        work = Path(directory)
        with duckdb.connect(str(work / "baseline.duckdb"),
                            config={"threads": 4, "memory_limit": "2GB"}) as db:
            dataset = Dataset(db, ROOT / "data")
            write_answers(dataset, policy, work)
        for name in ("answer.csv", "answer_extra.csv"):
            (work / name).replace(output_dir / name)
    print(f"Готовы answer.csv и answer_extra.csv в {output_dir}")


if __name__ == "__main__":
    main()
