import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .dataset import Dataset
from .holdout import DAY_US, load_targets
from .policy import TOP_K
from .policies import POLICIES


DISCOUNTS = [1 / math.log2(rank + 1) for rank in range(1, TOP_K + 1)]


class Evaluator:
    def __init__(self, dataset, targets):
        self.dataset = dataset
        self.targets = targets  # request_id -> множество допустимых целевых item_id

    def evaluate(self, policy):
        policy.prepare(self.dataset)
        total = positive = target_count = 0
        ndcg_sum = recall_sum = 0.0
        for request, _ in self.dataset.requests():
            prediction = policy.predict(request, self.dataset)
            total += 1
            targets = self.targets.get(request.request_id)
            if not targets:
                continue
            positive += 1
            target_count += len(targets)
            dcg = sum(w for item, w in zip(prediction.items, DISCOUNTS) if item in targets)
            ideal = sum(DISCOUNTS[:len(targets)])
            ndcg_sum += dcg / ideal
            recall_sum += len(targets.intersection(prediction.candidates)) / len(targets)

        return {
            "requests": total,
            "requests_with_targets": positive,
            "targets": target_count,
            "ndcg10_positive": ndcg_sum / positive if positive else None,
            "recall100_positive": recall_sum / positive if positive else None,
            "ndcg10_all": ndcg_sum / total if total else None,
        }


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--compare", action="store_true", help="Сравнить бейзлайн с недавними просмотрами")
    choice.add_argument("--policies", nargs="+", choices=POLICIES, help="Сравнить выбранные политики")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    work = root / "work"
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp, duckdb.connect(
        str(Path(tmp) / "holdout.duckdb"), config={"threads": 4, "memory_limit": "2GB"}
    ) as db:
        dataset = Dataset(db, root / "data", cutoff_us=-DAY_US)
        targets = load_targets(dataset, root / "data")
        evaluator = Evaluator(dataset, targets)
        if args.policies:
            report = {name: evaluator.evaluate(POLICIES[name]()) for name in args.policies}
        elif args.compare:
            report = {
                "favorites_popular": evaluator.evaluate(POLICIES["baseline"]()),
                "favorites_views_popular": evaluator.evaluate(POLICIES["views"]()),
            }
        else:
            report = evaluator.evaluate(POLICIES["baseline"]())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
