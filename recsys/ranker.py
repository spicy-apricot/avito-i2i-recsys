from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .holdout import DAY_US


CATEGORIES = ("microcat_id", "region_id", "location_id")
FEATURES = (
    "candidate_position", "graph_best_position", "graph_anchor_count", "is_favorite",
    "user_item_views", "user_item_view_days", "since_last_view_us", *CATEGORIES,
    "views_24h", "views_7d", "viewers_24h", "viewers_7d", "favorites_24h", "favorites_7d",
    "messages_24h", "messages_7d", "senders_24h", "senders_7d", "conversion_viewers",
    "conversion_senders", "local_rank", "regional_rank", "contact_rate",
)


def _pool(frame, threads, label=None):
    features = {}
    for name in FEATURES:
        column = frame[name]
        if name in CATEGORIES:
            # Преобразуем в строки только разные ID. CatBoost одинаково кодирует
            # категорию при обучении и при выдаче, даже если набор ID изменился.
            cats = column.astype("Int32").astype("category").cat.rename_categories(str)
            features[name] = cats.cat.add_categories(["missing"]).fillna("missing")
        else:
            features[name] = column.astype("float32")
    return Pool(pd.DataFrame(features, copy=False), label=label, cat_features=list(CATEGORIES),
                thread_count=threads)


def fit_ranker(train_paths, *, threads=4):
    """Обучить классификатор на всех единицах и примерно 1% нулей заданных часов."""
    paths = [str(path) for path in train_paths]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Передайте непустой список разных обучающих файлов")

    with duckdb.connect(config={"threads": threads, "memory_limit": "1GB"}) as db:
        # Читаем только колонку времени до отбора нулей. Так граница относится
        # ко всем срезам, даже если последний не дал ни одного примера.
        last_cutoff, = db.execute("SELECT max(cutoff_us) FROM read_parquet(?)", [paths]).fetchone()
        # Один и тот же кандидат одного среза попадёт во все выборки,
        # которые включают этот срез. Порядок тоже фиксируем для CatBoost.
        rows = db.execute(f"""
            SELECT {', '.join(FEATURES)}, label
            FROM read_parquet(?)
            WHERE label = 1 OR hash(cutoff_us, request_id, item_id) % 100 = 0
            ORDER BY cutoff_us, request_id, item_id
        """, [paths]).fetchdf()

    labels = rows.pop("label")
    positives = int(labels.sum())
    counts = {"train_rows": len(labels), "positive_rows": positives,
              "negative_rows": len(labels) - positives}
    if not 0 < positives < len(labels):
        raise ValueError("В обучающей выборке нужны строки обоих классов")
    train = _pool(rows, threads, labels)
    del rows, labels
    model = CatBoostClassifier(
        loss_function="Logloss", iterations=250, depth=6, learning_rate=0.07,
        metadata={"labels_available_us": str(last_cutoff + DAY_US)},
        random_seed=42, thread_count=threads, max_ctr_complexity=1, used_ram_limit="2gb",
        allow_writing_files=False, verbose=False,
    )
    model.fit(train)
    return model, counts


def score_candidates(model, frame, *, threads=4):
    """Вернуть балл для сортировки. Из-за отбора нулей это не вероятность контакта."""
    return model.predict(_pool(frame, threads), prediction_type="RawFormulaVal",
                         thread_count=threads)


def save_ranker(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp) / path.name
        model.save_model(str(temporary), format="cbm")
        temporary.replace(path)


def load_ranker(path, *, cutoff_us=None):
    model = CatBoostClassifier().load_model(str(path))
    if cutoff_us is not None:
        try:
            available = int(model.get_metadata()["labels_available_us"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"В модели {path} нет корректной границы обучающих меток. "
                             "Повторите обучение для проверки по времени.") from exc
        if available > cutoff_us:
            raise ValueError(f"На момент среза {cutoff_us} обучающие метки модели {path} "
                             f"ещё не были доступны. Граница меток: {available}.")
    return model
