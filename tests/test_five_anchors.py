import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb

from recsys.dataset import Dataset
from recsys.evaluate import Evaluator
from recsys.five_anchors import FiveAnchors
from recsys.holdout import DAY_US, load_targets
from recsys.item_graph import build_graph
from recsys.item_stats import build_item_stats


class FiveAnchorsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = self.path = Path(tmp.name)
        db = duckdb.connect()
        self.addCleanup(db.close)
        catalog = db.sql("""
            SELECT i::INTEGER AS item_id, CASE WHEN i = 91 THEN 2 ELSE 1 END AS microcat_id,
                   CASE WHEN i = 92 THEN 2 ELSE 1 END AS region_id,
                   CASE WHEN i IN (1, 18) THEN 10 WHEN i != 90 THEN 20 END AS location_id
            FROM range(1, 205) t(i)
        """)
        catalog.write_parquet(str(path / "catalog.parquet"))
        requests = db.sql("""
            SELECT * FROM (VALUES ('a', 10, 1, 0), ('b', 99, 90, 0))
            AS r(request_id, user_id, anchor_item_id, anchor_view_offset_us)
        """)
        for name in ("requests", "requests_extra"):
            requests.write_parquet(str(path / f"{name}.parquet"))

        events = [
            (10, 1, "view", 0), (10, 2, "view", -1), (10, 2, "view", -2),
            (10, 3, "view", -7 * DAY_US), (10, 4, "view", -8 * DAY_US),
            (10, 5, "view", -9 * DAY_US), (10, 6, "view", -10 * DAY_US),
            (10, 7, "favorite", -30 * DAY_US), (10, 91, "view", 0), (10, 92, "view", 0),
            (10, 19, "first_text_message", 0), (10, 12, "first_text_message", 1),
            (30, 18, "view", 0), (31, 17, "first_text_message", -1),
            (32, 17, "first_text_message", -1),
        ]
        # Каждый из этих покупателей видел одну из опор и её соседей.
        for user, items in enumerate([(1, 11, 12, 19), (2, 12), (3, 13),
                                      (4, 14), (5, 15), (6, 16)], start=20):
            events.extend((user, item, "view", -20 * DAY_US) for item in items)
        db.execute("""
            CREATE TABLE events(user_id INT, item_id INT, event_type VARCHAR,
                                event_time_offset_us BIGINT)
        """)
        db.executemany("INSERT INTO events VALUES (?, ?, ?, ?)", events)
        db.sql("SELECT * FROM events JOIN catalog USING (item_id)").write_parquet(
            str(path / "history.parquet"))

        self.graph = path / "graph.duckdb"
        self.stats = path / "stats.duckdb"
        build_graph(path, self.graph)
        build_item_stats(path, self.stats)
        self.dataset = Dataset(db, path)
        self.policy = FiveAnchors(graph_path=self.graph, stats_path=self.stats)

    def test_candidates_and_evaluation(self):
        dataset = self.dataset
        self.policy.prepare(dataset)
        request, cold = (r for r, _ in dataset.requests())
        prediction = self.policy.predict(request, dataset)

        # 12 предлагают две опоры. 13–15 приходят от старых просмотров,
        # а 16 уже за лимитом опор. После графа идут локальное 18 и региональное 17.
        self.assertEqual(prediction.items, [7, 2, 12, 11, 13, 14, 15, 18, 17, 3])
        self.assertEqual(prediction.items, prediction.candidates[:10])
        self.assertEqual(len(prediction.candidates), 100)
        self.assertEqual(len(set(prediction.candidates)), 100)
        self.assertTrue({1, 19, 91, 92}.isdisjoint(prediction.candidates))
        graph_features = self.policy.graph_features(request)
        self.assertEqual(graph_features[12].best_position, 1)
        self.assertEqual(graph_features[12].anchor_count, 2)
        self.assertNotIn(16, graph_features)
        # У второго покупателя нет истории, у опоры нет соседей и локации.
        self.assertEqual(self.policy.predict(cold, dataset).items[0], 17)

        metrics = Evaluator(dataset, load_targets(dataset, self.path)).evaluate(self.policy)
        self.assertEqual(metrics["requests_with_targets"], 1)
        self.assertEqual(metrics["recall100_positive"], 1)
        self.assertAlmostEqual(metrics["ndcg10_positive"], 1 / math.log2(4))

    def test_snapshot_must_match_dataset(self):
        for file in (self.graph, self.stats):
            with self.subTest(file=file.name):
                with duckdb.connect(str(file)) as db:
                    db.execute("UPDATE snapshot SET cutoff_us = -1")
                with self.assertRaises(ValueError):
                    self.policy.prepare(self.dataset)
                with duckdb.connect(str(file)) as db:
                    db.execute("UPDATE snapshot SET cutoff_us = 0")

    def test_build_and_reuse_default_snapshots(self):
        policy = FiveAnchors()
        with (
            patch("recsys.five_anchor_snapshots.build_graph", wraps=build_graph) as graph,
            patch("recsys.five_anchor_snapshots.build_item_stats", wraps=build_item_stats) as stats,
        ):
            policy.prepare(self.dataset)
            policy.prepare(self.dataset)
            graph.assert_called_once()
            stats.assert_called_once()

    def test_partial_and_legacy_graphs(self):
        graph = self.path / "work" / "item_graph.duckdb"
        build_graph(self.path, graph, anchors=[1])
        request, _ = next(self.dataset.requests())
        for version in ("partial", "legacy"):
            with self.subTest(version=version):
                if version == "legacy":
                    with duckdb.connect(str(graph)) as db:
                        db.execute("ALTER TABLE snapshot DROP COLUMN full_graph")
                with self.assertRaises(ValueError):
                    FiveAnchors(graph_path=graph, stats_path=self.stats).prepare(self.dataset)
                # В режиме с автоматическими путями политика заменяет такой кэш.
                policy = FiveAnchors(stats_path=self.stats)
                policy.prepare(self.dataset)
                self.assertEqual(policy.graph_features(request)[12].anchor_count, 2)
