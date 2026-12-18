import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import pandas as pd
from catboost import CatBoostClassifier

from recsys.__main__ import write_answers
from recsys.candidate_features import feature_source
from recsys.candidate_rows import collect_candidates
from recsys.dataset import Dataset
from recsys.five_anchor_snapshots import resolve_snapshots
from recsys.five_anchors import FiveAnchors
from recsys.policies import POLICIES
from recsys.ranker import FEATURES, _pool, save_ranker, score_candidates


def create_data(db, path):
    catalog = db.sql("""
        SELECT i::INT AS item_id, CASE WHEN i = 120 THEN 2 ELSE 1 END AS microcat_id,
               1 AS region_id, 1 AS location_id FROM range(1, 121) t(i)
    """)
    catalog.write_parquet(str(path / "catalog.parquet"))
    db.sql("""
        SELECT * FROM (VALUES (1, 8, 'favorite', -4), (1, 2, 'first_text_message', -2),
            (1, 1, 'view', 0), (2, 1, 'view', -1), (2, 44, 'view', -2))
        AS h(user_id, item_id, event_type, event_time_offset_us) JOIN catalog USING (item_id)
    """).write_parquet(str(path / "history.parquet"))
    requests = db.sql("""
        SELECT 'r_' || u AS request_id, u::INT AS user_id,
               CASE WHEN u = 23 THEN 120 ELSE 1 END AS anchor_item_id, 0 AS anchor_view_offset_us
        FROM range(1, 24) t(u)
    """)
    requests.write_parquet(str(path / "requests_extra.parquet"))
    requests.filter("user_id IN (1, 23)").write_parquet(str(path / "requests.parquet"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return [(row["request_id"], list(map(int, row["item_ids"].split())))
                for row in csv.DictReader(file)]


class CatBoostPolicyTest(unittest.TestCase):
    def test_batch_csv_matches_scores_on_pointwise_features(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            path = Path(tmp)
            create_data(db, path)
            dataset = Dataset(db, path)
            graph, stats = resolve_snapshots(dataset, None, None)
            generator = FiveAnchors(graph_path=graph, stats_path=stats)
            generator.prepare(dataset)
            collect_candidates(dataset, generator, {})
            with feature_source(dataset, stats) as features:
                rows = features(db.table("candidate_rows")).order("request_id, candidate_position").df()

            # У такого дерева всего два возможных балла. В топ должны попасть
            # кандидаты ниже исходной десятки, а порядок внутри листа сохраниться.
            model = CatBoostClassifier(
                iterations=1, depth=1, random_seed=42, thread_count=1,
                metadata={"labels_available_us": "0"}, verbose=False, allow_writing_files=False,
            )
            model.fit(_pool(rows, 1, rows.candidate_position > 10))
            model_path = path / "test.cbm"
            save_ranker(model, model_path)
            rows["score"] = score_candidates(model, rows)
            expected = {}
            for request_id, group in rows.groupby("request_id"):
                order = group.sort_values(["score", "candidate_position"], ascending=[False, True])
                expected[request_id] = order.item_id.tolist()[:10]
            self.assertNotEqual(expected["r_1"], rows[rows.request_id == "r_1"].item_id.tolist()[:10])
            self.assertEqual(rows.score.nunique(), 2)

            policy = POLICIES["catboost"](model_path=model_path, graph_path=graph, stats_path=stats)
            # Кандидаты всех запросов занимают больше одного батча.
            with (patch("recsys.catboost_policy.BATCH_VECTORS", 1),
                  patch("recsys.catboost_policy.score_candidates", wraps=score_candidates) as scorer):
                write_answers(dataset, policy, path)
            self.assertGreater(scorer.call_count, 1)
            online = pd.concat([call.args[1] for call in scorer.call_args_list])
            columns = ["request_id", "item_id", *FEATURES]
            pd.testing.assert_frame_equal(
                online.sort_values(["request_id", "candidate_position"])[columns].reset_index(drop=True),
                rows[columns].reset_index(drop=True),
            )
            extra, primary = [], []
            for request, in_primary in dataset.requests():
                items = expected.get(request.request_id, [])
                prediction = policy.predict(request, dataset)
                self.assertEqual(prediction.candidates, generator.predict(request, dataset).candidates)
                self.assertEqual(prediction.items, items)
                row = (request.request_id, items)
                extra.append(row)
                if in_primary:
                    primary.append(row)
            self.assertEqual(dict(extra)["r_23"], [])
            self.assertEqual(read_csv(path / "answer.csv"), primary)
            self.assertEqual(read_csv(path / "answer_extra.csv"), extra)
