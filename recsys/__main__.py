import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .dataset import Dataset
from .policies import POLICIES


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
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--policy", choices=POLICIES, default="baseline")
    choice.add_argument("--views", dest="policy", action="store_const", const="views",
                        help="Добавить недавние просмотры")
    parser.add_argument("--model", type=Path, help="Путь к .cbm для политики catboost")
    args = parser.parse_args()
    if args.model is not None and args.policy != "catboost":
        parser.error("--model используется с --policy catboost")
    work_dir = ROOT / "work"
    work_dir.mkdir(exist_ok=True)
    policy_class = POLICIES[args.policy]
    policy = policy_class(model_path=args.model) if args.model is not None else policy_class()
    output_dir = ROOT if args.policy == "baseline" else work_dir / args.policy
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
