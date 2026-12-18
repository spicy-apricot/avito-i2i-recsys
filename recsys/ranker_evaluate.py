import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from .dataset import Dataset
from .evaluate import DISCOUNTS
from .holdout import HOUR_US, load_targets
from .policy import CANDIDATE_LIMIT, TOP_K
from .ranker import load_ranker, score_candidates


def check_report_path(output, inputs):
    destination = Path(output).resolve()
    for path in inputs:
        source = Path(path).resolve()
        if destination == source or (destination.exists() and source.exists() and destination.samefile(source)):
            raise ValueError(f"Файл отчёта совпадает с входным файлом: {source}")


def evaluate_slice(data_dir, parquet, hour, models, *, per_request=None, threads=4):
    """Сравнить ранкеры на всей выдаче часа с общим набором истинных целей."""
    if hour > -24:
        raise ValueError("После проверочного часа нужны полные сутки для разметки")
    if "generator" in models:
        raise ValueError("Имя generator зарезервировано для исходного порядка")
    if per_request is not None:
        per_request = Path(per_request)
        raw_inputs = [Path(data_dir) / f"{name}.parquet"
                      for name in ("history", "catalog", "requests", "requests_extra")]
        hours = [p for p in Path(parquet).parent.glob("hour_*.parquet")
                 if p.stem.removeprefix("hour_").removeprefix("-").isdecimal()]
        check_report_path(per_request, [parquet, *raw_inputs, *hours])
    cutoff = hour * HOUR_US
    with TemporaryDirectory() as tmp, duckdb.connect(
        str(Path(tmp) / "eval.duckdb"), config={"threads": threads, "memory_limit": "2GB"}
    ) as db:
        bounds = db.execute("SELECT min(cutoff_us), max(cutoff_us) FROM read_parquet(?)",
                            [str(parquet)]).fetchone()
        if bounds not in ((cutoff, cutoff), (None, None)):
            raise ValueError("Час в файле кандидатов отличается от часа проверки")
        dataset = Dataset(db, data_dir, cutoff_us=cutoff, request_window_us=HOUR_US)
        requests, = db.sql("SELECT count(*) FROM requests_extra").fetchone()
        targets = load_targets(dataset, data_dir)
        del dataset

        # У запросов без цели вклад в NDCG равен нулю при любом порядке.
        # Для каждого запроса с целью оцениваем всю сотню, включая отрицательные примеры.
        db.execute("CREATE TABLE goals(request_id VARCHAR)")
        if targets:
            db.append("goals", pd.DataFrame({"request_id": list(targets)}, dtype=object))
        users = dict(db.sql("""
            SELECT request_id, user_id FROM requests_extra SEMI JOIN goals USING (request_id)
        """).fetchall())
        orders = ["candidate_position"]
        score_columns = []
        for i in range(len(models)):
            score_columns.append(f"score_{i} DOUBLE")
            orders.append(f"score_{i} DESC, candidate_position")
        columns = ["request_id VARCHAR", "candidate_position INTEGER", "hit BOOLEAN", *score_columns]
        db.execute(f"CREATE TABLE scores ({', '.join(columns)})")
        with db.cursor() as reader:
            reader.execute("""
                SELECT p.* EXCLUDE (label) FROM read_parquet(?) p SEMI JOIN goals USING (request_id)
            """, [str(parquet)])
            while not (batch := reader.fetch_df_chunk(32)).empty:
                scores = batch[["request_id", "candidate_position"]].copy()
                scores["request_id"] = scores.request_id.astype(object)
                scores["hit"] = [item in targets[request] for request, item
                                 in zip(batch.request_id, batch.item_id)]
                for i, model in enumerate(models.values()):
                    scores[f"score_{i}"] = score_candidates(model, batch, threads=threads)
                db.append("scores", scores)

        # list(hit ORDER BY ...) даёт для каждого запроса последовательность нулей и единиц.
        lists = ", ".join(f"list(hit ORDER BY {order})" for order in orders)
        ranked_rows = db.sql(f"SELECT request_id, {lists} FROM scores GROUP BY request_id").fetchall()
        rankings = {request: hits for request, *hits in ranked_rows}

    methods = ["generator", *models]
    details = []
    for request, items in targets.items():
        ideal = sum(DISCOUNTS[:len(items)])
        for method, hits in zip(methods, rankings.get(request, [()] * len(methods))):
            ndcg = sum(discount for hit, discount in zip(hits, DISCOUNTS) if hit) / ideal
            details.append((request, users[request], method, len(items), ndcg,
                            sum(hits[:TOP_K]) / len(items), sum(hits[:CANDIDATE_LIMIT]) / len(items)))

    results = pd.DataFrame(details, columns=["request_id", "user_id", "method", "targets", "ndcg10",
                                            "recall10", "recall100"])
    if per_request is not None:
        per_request.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=per_request.parent) as tmp, duckdb.connect() as out:
            staged = Path(tmp) / "report.parquet"
            out.from_df(results.astype({"request_id": object, "method": object})).write_parquet(
                str(staged))
            staged.replace(per_request)

    metrics = {}
    for method in methods:
        rows = results[results.method == method]
        metrics[method] = {
            "ndcg10_positive": rows.ndcg10.mean() if len(rows) else None,
            "ndcg10_all": rows.ndcg10.sum() / requests if requests else None,
            "recall10_positive": rows.recall10.mean() if len(rows) else None,
            "recall100_positive": rows.recall100.mean() if len(rows) else None,
        }
    return {"hour": hour, "requests": requests, "requests_with_targets": len(targets),
            "targets": sum(map(len, targets.values())), "methods": metrics}


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Сравнить CatBoost и исходный порядок генератора")
    parser.add_argument("--model", type=Path, action="append", default=[],
                        help="Файл модели. Параметр можно повторять для сравнения моделей")
    parser.add_argument("--hour", type=int, default=-24)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--pointwise-dir", type=Path, default=root / "work" / "pointwise")
    parser.add_argument("--per-request", type=Path, help="Сохранить метрики по запросам в Parquet")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if len({path.stem for path in args.model}) != len(args.model):
        parser.error("У сравниваемых моделей должны быть разные имена файлов")
    if args.per_request is not None:
        try:
            check_report_path(args.per_request, args.model)
        except ValueError as exc:
            parser.error(str(exc))
    try:
        models = {path.stem: load_ranker(path, cutoff_us=args.hour * HOUR_US) for path in args.model}
    except ValueError as exc:
        parser.error(str(exc))
    report = evaluate_slice(args.data_dir, args.pointwise_dir / f"hour_{args.hour}.parquet",
                            args.hour, models, per_request=args.per_request, threads=args.threads)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
