import tempfile
import unittest
from pathlib import Path

import duckdb

from recsys.dataset import Dataset
from recsys.holdout import DAY_US
from recsys.recent_views import FavoritesViewsPopular


class RecentViewsTest(unittest.TestCase):
    def test_order_and_view_window(self):
        cutoff = -DAY_US
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            path = Path(tmp)
            db.execute("""
                CREATE TABLE events(user_id INT, item_id INT, event_type VARCHAR,
                    event_time_offset_us BIGINT, microcat_id INT, region_id INT)
            """)
            # Покупатель 50 видел все объявления до начала недели.
            db.execute("""
                INSERT INTO events SELECT 50, id, 'view', ?, 1, 1 FROM range(1,15) t(id)
            """, [cutoff - 8 * DAY_US])
            # Смещения в этом списке заданы относительно среза.
            events = [
                (10, 1, "view", 0, 1, 1),  # при равенстве с 14 опорой становится 1
                (10, 11, "favorite", -100, 1, 1),
                (10, 11, "view", -2, 1, 1),
                (10, 12, "view", -90, 1, 1),
                (10, 12, "view", -3, 1, 1),
                (10, 10, "view", -3, 1, 1),  # при равенстве 10 раньше 12
                (10, 3, "view", -4, 1, 1),
                (10, 9, "view", -7 * DAY_US, 1, 1),
                (10, 8, "view", -7 * DAY_US - 1, 1, 1),
                (10, 14, "view", 0, 1, 1),  # просмотр ровно на срезе уже доступен
                (10, 8, "view", 1, 1, 1),   # этот просмотр ещё недоступен
                (20, 13, "view", -2, 1, 1),
                (20, 7, "first_text_message", -2, 1, 1),  # первый по популярности
                (10, 6, "first_text_message", -50, 1, 1),
                (10, 6, "view", -4, 1, 1),
                (10, 15, "view", -2, 1, 2),  # чужой регион
                (10, 16, "view", -2, 2, 1),  # чужая микрокатегория
            ]
            db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?)", [
                (user, item, kind, cutoff + offset, microcat, region)
                for user, item, kind, offset, microcat, region in events
            ])
            db.table("events").write_parquet(str(path / "history.parquet"))
            dataset = Dataset(db, path, cutoff_us=cutoff)
            policy = FavoritesViewsPopular()
            policy.prepare(dataset)
            request = next(r for r, _ in dataset.requests() if r.anchor_item_id == 1)
            result = policy.predict(request, dataset)

            expected = [11, 14, 10, 12, 3, 7, 2, 4, 5, 8, 9, 13]
            self.assertEqual(result.candidates, expected)
            self.assertEqual(result.items, expected[:10])
