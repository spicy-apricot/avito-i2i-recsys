import tempfile
import unittest
from pathlib import Path

import duckdb

from recsys.__main__ import write_answers
from recsys.baseline import FavoritesThenPopular
from recsys.dataset import Dataset
from recsys.policy import Policy


class FixedPolicy(Policy):
    def prepare(self, dataset):
        pass

    def generate_candidates(self, request):
        return [1, 2, 2, 5, 6, 8, 9, 100]

    def rank(self, request, candidates):
        return sorted(candidates, reverse=True)


class PolicyTest(unittest.TestCase):
    def test_batch_and_policy_switch(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            path = Path(tmp)
            db.sql("""
                SELECT * FROM (VALUES (1,1,1), (2,1,1), (3,1,1), (4,1,1),
                    (5,1,1), (6,1,1), (7,1,1), (8,2,1), (9,1,2), (12,1,1))
                AS c(item_id, microcat_id, region_id)
            """).write_parquet(str(path / "catalog.parquet"))
            db.sql("""
                SELECT * FROM (VALUES (10,2,'favorite',-9), (10,2,'favorite',-2),
                    (10,3,'favorite',-2), (10,12,'favorite',-1), (10,3,'first_text_message',0),
                    (10,4,'view',-1), (10,5,'first_text_message',-90),
                    (20,6,'first_text_message',-1), (20,6,'first_text_message',-2),
                    (21,7,'first_text_message',-604800000000),
                    (22,7,'first_text_message',-3), (23,4,'first_text_message',-604800000001))
                AS h(user_id, item_id, event_type, event_time_offset_us)
            """).write_parquet(str(path / "history.parquet"))
            requests = db.sql("""
                SELECT * FROM (VALUES ('a',10,1,-2), ('b',11,8,-2))
                AS r(request_id, user_id, anchor_item_id, anchor_view_offset_us)
            """)
            requests.write_parquet(str(path / "requests_extra.parquet"))
            requests.filter("request_id = 'a'").write_parquet(str(path / "requests.parquet"))

            dataset = Dataset(db, path)
            write_answers(dataset, FavoritesThenPopular(), path)
            primary = "request_id,item_ids\na,12 2 3 7 6 4\n"
            self.assertEqual((path / "answer.csv").read_text(), primary)
            self.assertEqual((path / "answer_extra.csv").read_text(), primary + "b,\n")

            # Вторая политика предлагает опору, дубль, прежний контакт, чужие
            # группы и отсутствующий ID. Общий код оставляет только 6 и 2.
            write_answers(dataset, FixedPolicy(), path)
            self.assertEqual((path / "answer.csv").read_text(), "request_id,item_ids\na,6 2\n")
