import tempfile
import unittest
from pathlib import Path

import duckdb

from recsys.holdout import DAY_US, HOUR_US
from recsys.item_stats import build_item_stats


class ItemStatsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.output = self.data / "stats.duckdb"

    def write_data(self, catalog, events):
        with duckdb.connect() as db:
            db.execute("CREATE TABLE catalog(item_id INT, microcat_id INT, region_id INT, location_id INT)")
            db.executemany("INSERT INTO catalog VALUES (?, ?, ?, ?)", catalog)
            db.execute("""
                CREATE TABLE history(user_id INT, item_id INT, event_type VARCHAR,
                    event_time_offset_us BIGINT, microcat_id INT, region_id INT, location_id INT)
            """)
            groups = {item: group for item, *group in catalog}
            rows = [(*event, *groups.get(event[1], (1, 1, 10))) for event in events]
            if rows:
                db.executemany("INSERT INTO history VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
            for name in ("catalog", "history"):
                db.table(name).write_parquet(str(self.data / f"{name}.parquet"))

    def test_event_counts_and_popularity_ranks(self):
        catalog = [(item, 1, 1, 10) for item in (1, 2, 3, 4)]
        catalog += [(5, 1, 1, 11), (6, 1, 2, 10), (7, 2, 1, 10),
                    (8, 1, 1, None), (9, 1, None, 10)]
        events = [
            (10, 1, "view", 0), (10, 1, "view", -1), (11, 1, "view", -DAY_US),
            (12, 1, "view", -7 * DAY_US), (13, 1, "view", 1),
            (10, 1, "favorite", 0), (11, 1, "favorite", -DAY_US),
            (12, 1, "first_text_message", 0), (12, 1, "first_text_message", -1),
            (13, 1, "first_text_message", -DAY_US),
            (20, 2, "view", -1), (21, 2, "view", -1), (30, 3, "view", -1),
        ]
        # У второго объявления больше сообщений, но их отправил один покупатель.
        events.extend((20, 2, "first_text_message", -i) for i in range(4))
        events.extend((40, item, "view", 0) for item in (5, 6, 7, 8, 9))
        self.write_data(catalog, events)
        build_item_stats(self.data, self.output)
        with duckdb.connect(str(self.output), read_only=True) as db:
            counts = db.execute("""
                SELECT views_24h, viewers_24h, favorites_24h, messages_24h, senders_24h,
                       views_7d, viewers_7d, favorites_7d, messages_7d, senders_7d
                FROM item_stats WHERE item_id = 1
            """).fetchone()
            self.assertEqual(counts, (2, 1, 1, 2, 1, 3, 2, 2, 3, 2))
            ranks = db.execute("""
                SELECT item_id, local_rank, regional_rank FROM item_stats ORDER BY item_id
            """).fetchall()
            self.assertEqual(ranks, [(1, 2, 1), (2, 1, 2), (3, 3, 3), (4, None, 4),
                                     (5, 1, 5), (6, 1, 1), (7, 1, 1), (8, None, 6),
                                     (9, None, None)])

    def test_conversion_uses_first_view_in_mature_cohort(self):
        day = DAY_US
        message = "first_text_message"
        self.write_data([(item, 1, 1, 10) for item in (1, 2, 3)], [
            (10, 1, "view", -8 * day + 1), (10, 1, message, -7 * day + 1),
            (11, 1, "view", -day), (11, 1, message, 0),
            (12, 1, "view", -3 * day), (12, 1, "view", -2 * day),
            (12, 1, message, -2 * day + 1),  # Поздно относительно первого просмотра.
            (13, 1, "view", -8 * day), (14, 1, "view", -day + 1),
            (15, 1, message, -9 * day), (15, 1, "view", -3 * day),
            (16, 1, "view", -2 * day), (16, 1, message, -2 * day),
            (20, 2, "view", -2 * day),
            (20, 99, "view", -2 * day),  # Объявление вне каталога.
        ])
        build_item_stats(self.data, self.output)
        with duckdb.connect(str(self.output), read_only=True) as db:
            prior = db.execute("SELECT base_contact_rate FROM snapshot").fetchone()[0]
            self.assertAlmostEqual(prior, 2 / 4)
            rows = db.execute("""
                SELECT conversion_viewers, conversion_senders, contact_rate
                FROM item_stats ORDER BY item_id
            """).fetchall()
            self.assertEqual([(n, k) for n, k, _ in rows], [(3, 2), (1, 0), (0, 0)])
            for n, k, rate in rows:
                self.assertAlmostEqual(rate, (k + 20 * prior) / (n + 20))

    def test_rebuild_expires_old_events_and_includes_new_ones(self):
        self.write_data([(1, 1, 1, 10), (2, 1, 1, 10)], [
            (10, 1, "favorite", -7 * DAY_US - HOUR_US),
            (10, 1, "view", -DAY_US - HOUR_US), (20, 2, "view", -HOUR_US),
        ])
        for hour, expected in [
            (-2, [(1, 1, 1)]),
            (-1, [(1, 0, 0), (2, 1, 0)]),
        ]:
            build_item_stats(self.data, self.output, cutoff_hour=hour)
            with duckdb.connect(str(self.output), read_only=True) as db:
                self.assertEqual(db.execute("SELECT cutoff_us FROM snapshot").fetchall(),
                                 [(hour * HOUR_US,)])
                rows = db.execute("""
                    SELECT item_id, views_24h, favorites_7d FROM item_stats ORDER BY item_id
                """).fetchall()
                self.assertEqual(rows, expected)

    def test_empty_history(self):
        self.write_data([(1, 1, 1, 10)], [])
        build_item_stats(self.data, self.output)
        with duckdb.connect(str(self.output), read_only=True) as db:
            self.assertEqual(db.execute("SELECT base_contact_rate FROM snapshot").fetchall(), [(0,)])
            self.assertEqual(db.execute("""
                SELECT item_id, views_7d, conversion_viewers, conversion_senders, contact_rate
                FROM item_stats
            """).fetchall(), [(1, 0, 0, 0, 0)])
