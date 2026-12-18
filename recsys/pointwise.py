import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .candidate_features import feature_source
from .candidate_rows import collect_candidates
from .dataset import Dataset
from .five_anchor_snapshots import resolve_snapshots
from .five_anchors import FiveAnchors
from .holdout import HOUR_US, load_targets


def build_slice(data_dir: Path, output_dir: Path, cutoff_hour: int, *, graph_path=None,
                stats_path=None) -> dict:
    """Записать кандидатов и признаки одного часа с полностью наблюдаемыми метками."""
    if cutoff_hour > -24:
        raise ValueError("Для меток нужны полные сутки после среза: последний доступный час −24")
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"hour_{cutoff_hour}.parquet"
    with TemporaryDirectory(dir=output_dir) as tmp:
        work = Path(tmp)
        with duckdb.connect(str(work / "examples.duckdb"),
                            config={"threads": 4, "memory_limit": "2GB"}) as db:
            dataset = Dataset(db, data_dir, cutoff_us=cutoff_hour * HOUR_US, request_window_us=HOUR_US)
            graph, stats = resolve_snapshots(dataset, graph_path, stats_path)
            policy = FiveAnchors(graph_path=graph, stats_path=stats)
            policy.prepare(dataset)
            targets = load_targets(dataset, data_dir)
            report = collect_candidates(dataset, policy, targets)
            del policy, targets
            with feature_source(dataset, stats) as feature_rows:
                examples = feature_rows(db.table("candidate_rows"))
                examples.write_parquet(str(work / filename), compression="zstd")
        (work / filename).replace(output_dir / filename)
    return {"cutoff_hour": cutoff_hour, **report}


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Собрать почасовые примеры для ранкера")
    parser.add_argument("--start-hour", required=True, type=int, help="Первый час относительно сбора данных")
    parser.add_argument("--end-hour", type=int, help="Последний час включительно (по умолчанию первый)")
    parser.add_argument("--output-dir", type=Path, default=root / "work" / "pointwise")
    args = parser.parse_args()
    end_hour = args.start_hour if args.end_hour is None else args.end_hour
    if not args.start_hour <= end_hour <= -24:
        parser.error("Нужен диапазон start-hour ≤ end-hour ≤ −24")
    for hour in range(args.start_hour, end_hour + 1):
        report = build_slice(root / "data", args.output_dir, hour)
        print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
