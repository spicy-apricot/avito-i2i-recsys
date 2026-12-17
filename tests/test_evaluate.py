import math
import tempfile
import unittest
from pathlib import Path

import duckdb

from recsys.dataset import Dataset
from recsys.evaluate import Evaluator
from recsys.holdout import DAY_US, load_targets
from recsys.policy import Policy


class ReverseOrder(Policy):
    def prepare(self, dataset):
        pass

    def generate_candidates(self, request):
        return range(1, 115)

    def rank(self, request, candidates):
        return sorted(candidates, reverse=True)


class EvaluatorTest(unittest.TestCase):
    def test_holdout_and_two_ranking_stages(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            path = Path(tmp)
            cutoff = -DAY_US
            db.sql("""
                CREATE TABLE events(user_id INT, item_id INT, event_type VARCHAR,
                                    event_time_offset_us BIGINT, microcat_id INT, region_id INT)
            """)
            # Весь каталог, кроме 999, известен до отсечения.
            db.execute("""
                INSERT INTO events SELECT 50, id, 'favorite', ?, 1, 1 FROM range(1,115) t(id)
            """, [cutoff - DAY_US])
            db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?)", [
                (1, 1, "view", cutoff, 1, 1),
                (1, 4, "first_text_message", cutoff - 2, 1, 1),
                (2, 1, "view", cutoff - 1, 1, 1),
                (3, 1, "view", cutoff - DAY_US // 4, 1, 1),  # уже вне окна запросов
                (1, 3, "first_text_message", cutoff, 1, 1),  # уже писал на момент среза
                (1, 101, "first_text_message", cutoff + 1, 1, 1),
                (1, 110, "first_text_message", cutoff + 2, 1, 1),
                (1, 3, "first_text_message", cutoff + 3, 1, 1),
                (1, 1, "first_text_message", cutoff + 4, 1, 1),    # опора
                (1, 4, "first_text_message", cutoff + 4, 1, 1),    # прежний контакт
                (1, 999, "first_text_message", cutoff + 4, 1, 1),  # новое объявление
                (1, 5, "first_text_message", cutoff + DAY_US, 1, 1),  # конец окна
                (1, 7, "first_text_message", cutoff + DAY_US + 1, 1, 1),  # за окном
            ])
            db.table("events").write_parquet(str(path / "history.parquet"))
            dataset = Dataset(db, path, cutoff_us=cutoff)
            targets = load_targets(dataset, path)
            self.assertEqual(targets, {"v_1_1": {5, 101, 110}})
            report = Evaluator(dataset, targets).evaluate(ReverseOrder())
            self.assertEqual(report["requests"], 2)
            self.assertEqual(report["requests_with_targets"], 1)
            self.assertEqual(report["targets"], 3)
            # 5 и 101 в сотне кандидатов. В десятке только 101 на третьем месте.
            expected_dcg = 1 / math.log2(4)
            expected_ndcg = expected_dcg / (1 + 1 / math.log2(3) + 0.5)
            self.assertAlmostEqual(report["ndcg10_positive"], expected_ndcg)
            self.assertAlmostEqual(report["recall100_positive"], 2 / 3)
            self.assertAlmostEqual(report["ndcg10_all"], expected_ndcg / 2)

            empty_report = Evaluator(dataset, {}).evaluate(ReverseOrder())
            self.assertIsNone(empty_report["ndcg10_positive"])
            self.assertIsNone(empty_report["recall100_positive"])
            self.assertEqual(empty_report["ndcg10_all"], 0)
