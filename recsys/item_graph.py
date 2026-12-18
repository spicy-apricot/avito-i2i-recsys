import argparse
from pathlib import Path
from time import perf_counter

import duckdb

from .snapshot import snapshot_database


MAX_NEIGHBORS = 50
ANCHORS_PER_BATCH = 10_000


def _build_edges(db, anchors):
    # Одна строка на покупателя и объявление, даже если просмотров было несколько.
    db.execute("""
        CREATE TEMP TABLE views AS
        SELECT DISTINCT h.user_id, h.item_id, c.microcat_id, c.region_id,
               hash(c.microcat_id, c.region_id) % 64 AS batch
        FROM history h JOIN catalog c USING (item_id)
        WHERE h.event_type = 'view' AND c.region_id IS NOT NULL AND c.microcat_id IS NOT NULL
        ORDER BY batch, h.item_id
    """)
    if anchors is None:
        db.execute("CREATE TEMP VIEW anchor_views AS SELECT * FROM views")
    else:
        if isinstance(anchors, Path):
            db.read_parquet(str(anchors)).project("anchor_item_id AS item_id").create_view("anchors")
        else:
            db.execute("CREATE TEMP TABLE anchors AS SELECT unnest(?::INTEGER[]) AS item_id",
                       [list(anchors)])
        db.execute("""
            CREATE TEMP TABLE anchor_views AS
            SELECT * FROM views SEMI JOIN anchors USING (item_id) ORDER BY batch, item_id
        """)

    db.execute("""
        CREATE TABLE item_graph (
            item_id INTEGER,
            neighbors STRUCT(item_id INTEGER, common_viewers INTEGER)[]
        )
    """)
    # В крупных регионах одна группа содержит сотни тысяч объявлений.
    # Делим ещё и по опорам, сохраняя всех возможных соседей в правой части JOIN.
    batches = db.execute("""
        WITH items AS (SELECT DISTINCT batch, item_id FROM anchor_views),
        numbered AS (
            SELECT batch, item_id,
                   (row_number() OVER (PARTITION BY batch ORDER BY item_id) - 1) // ? AS part
            FROM items
        )
        SELECT batch, min(item_id), max(item_id)
        FROM numbered GROUP BY batch, part ORDER BY batch, part
    """, [ANCHORS_PER_BATCH]).fetchall()
    for batch, first_item, last_item in batches:
        db.execute("""
            INSERT INTO item_graph
            WITH counts AS (
                SELECT a.item_id AS anchor, v.item_id, count(*)::INTEGER AS votes
                FROM anchor_views a JOIN views v USING (user_id, microcat_id, region_id, batch)
                WHERE a.batch = ? AND a.item_id BETWEEN ? AND ? AND a.item_id != v.item_id
                GROUP BY a.item_id, v.item_id
            )
            SELECT anchor, arg_min(
                struct_pack(item_id := item_id, common_viewers := votes),
                struct_pack(negative_votes := -votes, item_id := item_id), ?
            )
            FROM counts GROUP BY anchor
        """, [batch, first_item, last_item, MAX_NEIGHBORS])
    db.execute("CREATE UNIQUE INDEX graph_item_id ON item_graph(item_id)")


def build_graph(data_dir: Path, output: Path, *, cutoff_hour: int = 0, anchors=None):
    """Собрать один граф. Опоры — ID, Parquet с anchor_item_id или весь каталог."""
    with snapshot_database(data_dir, output, cutoff_hour) as (db, cutoff_us):
        _build_edges(db, anchors)
        db.execute("CREATE TABLE snapshot AS SELECT ?::BIGINT AS cutoff_us, ? AS full_graph",
                   [cutoff_us, anchors is None])
        if isinstance(anchors, Path):
            db.execute("DROP VIEW anchors")


def other_viewers_neighbors(edges, anchor_item_id, viewed_items):
    """Ранжировать сохранённых соседей по числу общих зрителей кроме покупателя."""
    seen_anchor = anchor_item_id in viewed_items
    result = []
    for item, votes in edges:
        if seen_anchor and item in viewed_items:
            votes -= 1
        if votes > 0:
            result.append((item, votes))
    result.sort(key=lambda pair: (-pair[1], pair[0]))
    return result


def neighbors(db, anchor_item_id, viewed_items=()):
    """Вернуть соседей. viewed_items — объявления, просмотренные покупателем к срезу графа."""
    row = db.execute("SELECT neighbors FROM item_graph WHERE item_id = ?", [anchor_item_id]).fetchone()
    if row is None:
        return []
    edges = ((edge["item_id"], edge["common_viewers"]) for edge in row[0])
    return other_viewers_neighbors(edges, anchor_item_id, viewed_items)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Собрать граф совместных просмотров на заданный час")
    parser.add_argument("--cutoff-hour", type=int, default=0, help="Смещение от момента сбора в часах")
    parser.add_argument("--anchors", type=Path,
                        help="Parquet с колонкой anchor_item_id (по умолчанию весь каталог)")
    parser.add_argument("--output", type=Path, default=root / "work" / "item_graph.duckdb")
    args = parser.parse_args()
    start = perf_counter()
    build_graph(root / "data", args.output, cutoff_hour=args.cutoff_hour, anchors=args.anchors)
    with duckdb.connect(str(args.output), read_only=True) as db:
        items, edges = db.execute("""
            SELECT count(*), coalesce(sum(len(neighbors)), 0) FROM item_graph
        """).fetchone()
    size = args.output.stat().st_size / 1024**2
    print(f"{items} опор с соседями, {edges} связей, {size:.1f} МиБ, {perf_counter() - start:.1f} с")


if __name__ == "__main__":
    main()
