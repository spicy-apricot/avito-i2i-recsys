from contextlib import contextmanager

from .five_anchor_data import _snapshot


@contextmanager
def feature_source(dataset, stats_path):
    """Подготовить признаки на один срез. Результат запроса читают внутри with."""
    db = dataset.db
    with _snapshot(dataset, stats_path, "feature_stats"):
        # Ноль смещения задаёт границу суток. Истинное календарное время неизвестно.
        db.execute("""
            CREATE TEMP TABLE user_item_history AS
            SELECT user_id, item_id,
                   bool_or(event_type = 'favorite') AS is_favorite,
                   count(*) FILTER (WHERE event_type = 'view') AS user_item_views,
                   count(DISTINCT CAST(make_timestamp(event_time_offset_us) AS DATE))
                       FILTER (WHERE event_type = 'view') AS user_item_view_days,
                   max(event_time_offset_us) FILTER (WHERE event_type = 'view') AS last_view_us
            FROM history SEMI JOIN requests_extra USING (user_id)
            WHERE event_type IN ('view', 'favorite')
            GROUP BY user_id, item_id
        """)

        def feature_rows(candidates):
            """Дополнить переданные строки. candidate_position сохраняет порядок выдачи."""
            current = candidates.filter(f"""
                CASE WHEN cutoff_us = {dataset.cutoff_us} THEN true
                     ELSE error('Кандидаты и признаки относятся к разным срезам') END
            """).set_alias("c")
            history = db.table("user_item_history").set_alias("h")
            stats = db.table("feature_stats.item_stats").set_alias("s")
            rows = current.join(history, "c.user_id = h.user_id AND c.item_id = h.item_id", how="left")
            return rows.join(stats, "c.item_id = s.item_id", how="left").project("""
                c.*, coalesce(h.is_favorite, false) AS is_favorite,
                coalesce(h.user_item_views, 0) AS user_item_views,
                coalesce(h.user_item_view_days, 0) AS user_item_view_days,
                c.cutoff_us - h.last_view_us AS since_last_view_us,
                s.* EXCLUDE (item_id)
            """)

        try:
            yield feature_rows
        finally:
            db.execute("DROP TABLE user_item_history")
