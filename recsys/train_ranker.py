import argparse
import json
from pathlib import Path
from time import perf_counter

from .ranker import FEATURES, fit_ranker, save_ranker


ROOT = Path(__file__).resolve().parents[1]


def training_hours(hours, validation_hour):
    """К началу валидации для последнего часа уже известны метки за следующие сутки."""
    if hours <= 0 or validation_hour > -24:
        raise ValueError("Нужны положительное число часов и срез валидации не позднее −24")
    last_hour = validation_hour - 24
    return range(last_hour - hours + 1, last_hour + 1)


def main():
    parser = argparse.ArgumentParser(description="Обучить pointwise-ранкер на почасовых Parquet")
    parser.add_argument("--hours", type=int, nargs="+", default=[10],
                        help="Сколько часов взять для обучения (по умолчанию 10)")
    parser.add_argument("--validation-hour", type=int, default=-24)
    parser.add_argument("--pointwise-dir", type=Path, default=ROOT / "work" / "pointwise")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "work" / "ranker")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for hours in args.hours:
        try:
            window = training_hours(hours, args.validation_hour)
        except ValueError as exc:
            parser.error(str(exc))
        paths = [args.pointwise_dir / f"hour_{h}.parquet" for h in window]
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            parser.error("Сначала соберите часовые срезы: " + ", ".join(missing))
        start = perf_counter()
        model, sample = fit_ranker(paths, threads=args.threads)
        path = args.output_dir / f"catboost_{hours}h_until_{window[-1]}.cbm"
        save_ranker(model, path)
        report = {
            "first_hour": window[0], "last_hour": window[-1], "hours": hours,
            "features": len(FEATURES), **sample, "seconds": round(perf_counter() - start, 1),
        }
        path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
