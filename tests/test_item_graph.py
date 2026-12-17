import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb

from recsys.item_graph import build_graph, neighbors


HOUR_US = 3_600_000_000


class ItemGraphTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.output = self.path / "graph.duckdb"

    def write_data(self, catalog, events):
        with duckdb.connect() as db:
            db.execute("CREATE TABLE catalog(item_id INT, microcat_id INT, region_id INT)")
            db.executemany("INSERT INTO catalog VALUES (?, ?, ?)", catalog)
            db.execute("""
                CREATE TABLE history(user_id INT, item_id INT, event_type VARCHAR,
                    event_time_offset_us BIGINT, microcat_id INT, region_id INT)
            """)
            db.executemany("INSERT INTO history VALUES (?, ?, ?, ?, ?, ?)", events)
            for name in ("catalog", "history"):
                db.table(name).write_parquet(str(self.path / f"{name}.parquet"))

    def test_common_viewers_and_buyers_own_vote(self):
        catalog = [(item, 1, 1) for item in (1, 2, 3, 4, 8, 9)]
        catalog += [(6, 2, 1), (7, 1, 2)]
        events = [
            (10, 1, "view", -10), (10, 1, "view", -9), (10, 3, "view", -8),
            (10, 3, "view", -7), (10, 4, "view", -6), (10, 6, "view", -5),
            (10, 7, "view", -4), (10, 8, "favorite", -3),
            (10, 9, "first_text_message", -2), (10, 99, "view", -1),
            (20, 3, "view", -100 * HOUR_US), (20, 2, "view", -2), (20, 1, "view", 0),
        ]
        self.write_data(catalog, [(*event, 1, 1) for event in events])
        # Одна опора на пакет. Соседи из других пакетов всё равно учитываются.
        with patch("recsys.item_graph.ANCHORS_PER_BATCH", 1):
            build_graph(self.path, self.output)
        with duckdb.connect(str(self.output), read_only=True) as db:
            self.assertEqual(neighbors(db, 1), [(3, 2), (2, 1), (4, 1)])
            self.assertIn((1, 2), neighbors(db, 3))
            self.assertEqual(neighbors(db, 1, {1, 3, 4}), [(2, 1), (3, 1)])
            self.assertEqual(neighbors(db, 1, {3, 4}), neighbors(db, 1))
            self.assertEqual(neighbors(db, 99), [])

    def test_hour_boundary_and_rebuild(self):
        cutoff = -HOUR_US
        self.write_data([(1, 1, 1), (2, 1, 1), (3, 1, 1), (4, 1, 2)], [
            (10, 1, "view", cutoff - 2, 1, 1),
            (10, 4, "view", cutoff - 1, 1, 2),
            (20, 4, "favorite", cutoff, 1, 1),  # К срезу у объявления сменился регион.
            (10, 2, "view", cutoff, 1, 1),
            (10, 3, "view", cutoff + 1, 1, 1),
        ])
        build_graph(self.path, self.output, cutoff_hour=-1, anchors=[1])
        with duckdb.connect(str(self.output), read_only=True) as db:
            self.assertEqual(neighbors(db, 1), [(2, 1), (4, 1)])
            self.assertEqual(neighbors(db, 2), [])

        with self.assertRaises(duckdb.IOException):
            build_graph(self.path, self.output, anchors=self.path / "missing.parquet")
        with duckdb.connect(str(self.output), read_only=True) as db:
            self.assertEqual(db.execute("SELECT cutoff_us FROM snapshot").fetchone(), (cutoff,))
            self.assertEqual(neighbors(db, 1), [(2, 1), (4, 1)])

        build_graph(self.path, self.output, cutoff_hour=0, anchors=[2])
        with duckdb.connect(str(self.output), read_only=True) as db:
            self.assertEqual(neighbors(db, 1), [])
            self.assertEqual(neighbors(db, 2), [(1, 1), (3, 1)])

    def test_top_fifty_with_ties(self):
        items = range(1, 54)
        events = [(10, item, "view", -1, 1, 1) for item in reversed(items)]
        events += [(20, item, "view", -1, 1, 1) for item in (1, 53)]
        self.write_data([(item, 1, 1) for item in items], events)
        build_graph(self.path, self.output, anchors=[1, 1])
        with duckdb.connect(str(self.output), read_only=True) as db:
            expected = [(53, 2)] + [(item, 1) for item in range(2, 51)]
            self.assertEqual(neighbors(db, 1), expected)
