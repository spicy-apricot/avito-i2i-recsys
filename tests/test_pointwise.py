import tempfile
import unittest
from pathlib import Path

import duckdb

from recsys.candidate_features import feature_source
from recsys.candidate_rows import candidate_items
from recsys.dataset import Dataset
from recsys.five_anchor_snapshots import resolve_snapshots
from recsys.five_anchors import FiveAnchors
from recsys.holdout import DAY_US, HOUR_US
from recsys.pointwise import build_slice


class PointwiseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "data"
        self.data.mkdir()
        self.output = Path(tmp.name) / "samples"
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("""
            CREATE TABLE events(user_id INTEGER, item_id INTEGER, event_type VARCHAR,
                                event_time_offset_us BIGINT)
        """)
        c = -DAY_US
        # 155 присутствует в каталоге, но останется за сотней регионального топа.
        self.db.execute("INSERT INTO events SELECT 80, i, 'favorite', ? FROM range(1, 161) t(i)",
                        [c - 4 * DAY_US])
        self.db.executemany("INSERT INTO events VALUES (?, ?, ?, ?)", [
            (10, 2, "view", c - DAY_US - 1), (10, 2, "view", c - DAY_US),
            (10, 2, "view", c - DAY_US + 1), (10, 2, "favorite", c - DAY_US),
            (30, 1, "view", c - 3 * DAY_US), (30, 3, "view", c - 3 * DAY_US),
            (10, 4, "first_text_message", c), (10, 7, "view", c - 1), (10, 1, "view", c),
            (11, 1, "view", c - 1), (12, 1, "view", c - 1),
            (98, 1, "view", c - HOUR_US),
            (10, 2, "view", c + 1), (10, 3, "favorite", c + 1),
            (10, 2, "first_text_message", c + 2), (10, 3, "first_text_message", c + DAY_US),
            (10, 155, "first_text_message", c + 3), (11, 2, "first_text_message", c + 3),
            (10, 1, "first_text_message", c + 4), (10, 900, "first_text_message", c + 4),
        ])
        self.db.sql("""
            SELECT *, 1 AS microcat_id, 1 AS region_id, 1 AS location_id FROM events
        """).write_parquet(str(self.data / "history.parquet"))

    def test_examples_are_actual_candidates_with_asof_features(self):
        report = build_slice(self.data, self.output, -24)
        self.assertEqual((report["requests"], report["requests_with_targets"]), (3, 2))
        self.assertEqual((report["candidate_rows"], report["positive_rows"], report["targets"]),
                         (300, 3, 4))
        self.assertAlmostEqual(report["target_coverage"], 3 / 4)
        self.assertAlmostEqual(report["recall100_positive"], (2 / 3 + 1) / 2)

        rows = self.db.read_parquet(str(self.output / "hour_-24.parquet"))
        user = rows.filter("user_id = 10")
        self.assertEqual(rows.filter("label = 1").project("user_id, item_id")
                         .order("user_id, item_id").fetchall(), [(10, 2), (10, 3), (11, 2)])
        self.assertEqual(user.filter("item_id = 2").project("""
            is_favorite, user_item_views, user_item_view_days, since_last_view_us,
            views_24h, messages_24h, graph_best_position, graph_anchor_count
        """).fetchone(), (True, 3, 2, DAY_US - 1, 1, 0, None, 0))
        self.assertEqual(user.filter("item_id = 3").project("""
            is_favorite, user_item_views, since_last_view_us, graph_best_position, graph_anchor_count
        """).fetchone(), (False, 0, None, 1, 1))

        dataset = Dataset(self.db, self.data, cutoff_us=-DAY_US, request_window_us=HOUR_US)
        policy = FiveAnchors()
        policy.prepare(dataset)
        request = next(r for r, _ in dataset.requests() if r.user_id == 10)
        predicted = policy.predict(request, dataset).candidates
        expected = list(enumerate(predicted, 1))
        self.assertEqual(user.project("candidate_position, item_id").order("candidate_position")
                         .fetchall(), expected)

        # У будущего ранкера есть кандидаты и срез, а сообщений из будущего ещё нет.
        position, (item, best, count) = next(enumerate(candidate_items(dataset, policy, request), 1))
        serving = self.db.sql("""
            SELECT ? AS cutoff_us, ? AS request_id, ? AS user_id, ? AS anchor_item_id,
                   ? AS item_id, ? AS candidate_position, ? AS graph_best_position,
                   ? AS graph_anchor_count
        """, params=[dataset.cutoff_us, request.request_id, request.user_id, request.anchor_item_id,
                     item, position, best, count])
        _, stats = resolve_snapshots(dataset, None, None)
        with feature_source(dataset, stats) as feature_rows:
            online = feature_rows(serving)
            self.assertNotIn("label", online.columns)
            saved = user.filter(f"item_id = {item}").project(", ".join(online.columns))
            self.assertEqual(online.fetchone(), saved.fetchone())

    def test_empty_hour_and_incomplete_targets(self):
        report = build_slice(self.data, self.output, -85)
        self.assertEqual((report["requests"], report["candidate_rows"], report["targets"]), (0, 0, 0))
        rows = self.db.read_parquet(str(self.output / "hour_-85.parquet"))
        self.assertEqual(rows.aggregate("count(*)").fetchone(), (0,))
        self.assertIn("label", rows.columns)
        with self.assertRaises(ValueError):
            build_slice(self.data, self.output, -23)
        self.assertFalse((self.output / "hour_-23.parquet").exists())
