import argparse
from pathlib import Path
from time import perf_counter

import duckdb

from .holdout import DAY_US
from .snapshot import snapshot_database


def _count_events(db, table, since_us):
    db.execute(f"""
        CREATE TEMP TABLE {table} AS
        SELECT item_id,
               count(*) FILTER (WHERE event_type = 'view') AS views,
               count(DISTINCT user_id) FILTER (WHERE event_type = 'view') AS viewers,
               count(*) FILTER (WHERE event_type = 'favorite') AS favorites,
               count(*) FILTER (WHERE event_type = 'first_text_message') AS messages,
               count(DISTINCT user_id) FILTER (WHERE event_type = 'first_text_message') AS senders
        FROM history WHERE event_time_offset_us > ?
        GROUP BY item_id
    """, [since_us])


def _count_conversions(db, cutoff_us):
    # Оставляем сутки после каждого просмотра, чтобы у всех была одинаковая
    # возможность написать продавцу. Покупатель входит в когорту объявления один раз.
    db.execute("""
        CREATE TEMP TABLE conversions AS
        WITH first_views AS (
            SELECT item_id, user_id, min(event_time_offset_us) AS viewed_at
            FROM history SEMI JOIN catalog USING (item_id)
            WHERE event_type = 'view' AND event_time_offset_us > ? AND event_time_offset_us <= ?
            GROUP BY item_id, user_id
        ), first_messages AS (
            SELECT item_id, user_id, min(event_time_offset_us) AS contacted_at
            FROM history WHERE event_type = 'first_text_message'
            GROUP BY item_id, user_id
        )
        SELECT item_id, count(*) AS viewers,
               count(*) FILTER (WHERE contacted_at <= viewed_at + ?) AS senders
        FROM first_views LEFT JOIN first_messages USING (item_id, user_id)
        WHERE contacted_at IS NULL OR contacted_at > viewed_at
        GROUP BY item_id
    """, [cutoff_us - 8 * DAY_US, cutoff_us - DAY_US, DAY_US])


def build_item_stats(data_dir: Path, output: Path, *, cutoff_hour: int = 0):
    """Записать одну строку признаков на объявление текущего каталога."""
    with snapshot_database(data_dir, output, cutoff_hour) as (db, cutoff_us):
        _count_events(db, "day_counts", cutoff_us - DAY_US)
        _count_events(db, "week_counts", cutoff_us - 7 * DAY_US)
        _count_conversions(db, cutoff_us)
        db.execute("""
            CREATE TABLE snapshot AS
            SELECT ?::BIGINT AS cutoff_us,
                   coalesce(sum(senders) / nullif(sum(viewers), 0), 0.0) AS base_contact_rate
            FROM conversions
        """, [cutoff_us])
        db.execute("""
            CREATE TEMP TABLE counts AS
            SELECT c.item_id, c.microcat_id, c.region_id, c.location_id,
                   coalesce(d.views, 0) AS views_24h, coalesce(w.views, 0) AS views_7d,
                   coalesce(d.viewers, 0) AS viewers_24h, coalesce(w.viewers, 0) AS viewers_7d,
                   coalesce(d.favorites, 0) AS favorites_24h, coalesce(w.favorites, 0) AS favorites_7d,
                   coalesce(d.messages, 0) AS messages_24h, coalesce(w.messages, 0) AS messages_7d,
                   coalesce(d.senders, 0) AS senders_24h, coalesce(w.senders, 0) AS senders_7d,
                   coalesce(v.viewers, 0) AS conversion_viewers, coalesce(v.senders, 0) AS conversion_senders
            FROM catalog c LEFT JOIN day_counts d USING (item_id)
            LEFT JOIN week_counts w USING (item_id) LEFT JOIN conversions v USING (item_id)
        """)
        # Сортируем только столбцы, которые определяют место в топе.
        db.execute("""
            CREATE TEMP TABLE local_ranks AS
            SELECT item_id, row_number() OVER (
                PARTITION BY microcat_id, region_id, location_id
                ORDER BY viewers_24h DESC, viewers_7d DESC, item_id
            ) AS local_rank
            FROM counts WHERE viewers_7d > 0 AND location_id IS NOT NULL
                AND microcat_id IS NOT NULL AND region_id IS NOT NULL
        """)
        db.execute("""
            CREATE TEMP TABLE regional_ranks AS
            SELECT item_id, row_number() OVER (
                PARTITION BY microcat_id, region_id ORDER BY senders_7d DESC, item_id
            ) AS regional_rank
            FROM counts WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
        """)
        db.execute("""
            CREATE TABLE item_stats AS
            SELECT counts.*, local_rank, regional_rank,
                   (conversion_senders + 20 * base_contact_rate) / (conversion_viewers + 20) AS contact_rate
            FROM counts LEFT JOIN local_ranks USING (item_id) LEFT JOIN regional_ranks USING (item_id)
            CROSS JOIN snapshot
            ORDER BY item_id
        """)
        db.execute("CREATE UNIQUE INDEX stats_item_id ON item_stats(item_id)")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Собрать текущую статистику объявлений на заданный час")
    parser.add_argument("--cutoff-hour", type=int, default=0, help="Смещение от момента сбора данных в часах")
    parser.add_argument("--output", type=Path, default=root / "work" / "item_stats.duckdb")
    args = parser.parse_args()
    start = perf_counter()
    build_item_stats(root / "data", args.output, cutoff_hour=args.cutoff_hour)
    with duckdb.connect(str(args.output), read_only=True) as db:
        items = db.execute("SELECT count(*) FROM item_stats").fetchone()[0]
        rate = db.execute("SELECT base_contact_rate FROM snapshot").fetchone()[0]
    print(f"{items} объявлений, базовая конверсия {rate:.3%}, "
          f"{args.output.stat().st_size / 1024**2:.1f} МиБ, {perf_counter() - start:.1f} с")


if __name__ == "__main__":
    main()
