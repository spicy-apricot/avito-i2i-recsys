import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def candidate_items(dataset, policy, request):
    """Вернуть кандидатов в порядке генератора, лучшую позицию и число опор."""
    candidates = policy.predict(request, dataset).candidates
    features = policy.graph_features(request)
    for item in candidates:
        graph = features.get(item)
        if graph is None:
            yield item, None, 0
        else:
            yield item, graph.best_position, graph.anchor_count


def collect_candidates(dataset, policy, targets=None):
    """Собрать candidate_rows. Для выдачи опускаем targets и столбец label."""
    db = dataset.db
    db_path, = db.sql("""
        SELECT path FROM duckdb_databases() WHERE database_name = current_database()
    """).fetchone()
    directory = Path(db_path).parent if db_path else None
    requests = positive_requests = candidate_count = positive_rows = target_count = 0
    recall_sum = 0.0
    # Запись в то же соединение закрывает курсор dataset.requests(). Сохраняем
    # по одной строке на запрос и раскрываем списки, когда курсор уже исчерпан.
    with NamedTemporaryFile("w", dir=directory, suffix=".jsonl", encoding="utf-8") as file:
        for request, _ in dataset.requests():
            items, positions, counts = [], [], []
            for item, best_position, anchor_count in candidate_items(dataset, policy, request):
                items.append(item)
                positions.append(best_position)
                counts.append(anchor_count)
            record = {
                "request_id": request.request_id, "user_id": request.user_id,
                "anchor_item_id": request.anchor_item_id, "items": items,
                "positions": positions, "counts": counts,
            }
            requests += 1
            candidate_count += len(items)
            goal = targets.get(request.request_id, ()) if targets is not None else ()
            if goal:
                record["labels"] = [int(item in goal) for item in items]
                hits = sum(record["labels"])
                positive_requests += 1
                target_count += len(goal)
                positive_rows += hits
                recall_sum += hits / len(goal)
            file.write(json.dumps(record, separators=(",", ":")) + "\n")

        file.flush()
        # У запросов без целей массив labels отсутствует: все их обучающие метки нулевые.
        label_column = ", coalesce(unnest(labels), 0) AS label" if targets is not None else ""
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE candidate_rows AS
            SELECT ?::BIGINT AS cutoff_us, request_id, user_id, anchor_item_id,
                   unnest(items) AS item_id, generate_subscripts(items, 1)::INTEGER AS candidate_position,
                   unnest(positions) AS graph_best_position, unnest(counts) AS graph_anchor_count
                   {label_column}
            FROM read_ndjson(?, columns = {{
                request_id: 'VARCHAR', user_id: 'INTEGER', anchor_item_id: 'INTEGER',
                items: 'INTEGER[]', positions: 'INTEGER[]', counts: 'INTEGER[]', labels: 'INTEGER[]'
            }})
        """, [dataset.cutoff_us, file.name])

    return {
        "requests": requests, "requests_with_targets": positive_requests,
        "candidate_rows": candidate_count, "positive_rows": positive_rows, "targets": target_count,
        "target_coverage": positive_rows / target_count if target_count else None,
        "recall100_positive": recall_sum / positive_requests if positive_requests else None,
    }
