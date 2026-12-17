import tempfile
import unittest
from pathlib import Path

import duckdb

from recsys.dataset import Dataset
from recsys.holdout import DAY_US
from recsys.peers import PeerMessages, PeerViews


class PeerPolicyTest(unittest.TestCase):
    def test_votes_from_other_viewers_and_contact_times(self):
        hour = DAY_US // 24
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            path = Path(tmp)
            catalog = db.sql("""
                SELECT i::INT AS item_id, CASE WHEN i = 15 THEN 2 ELSE 1 END AS microcat_id,
                       CASE WHEN i = 14 THEN 2 ELSE 1 END AS region_id
                FROM range(1, 16) t(i)
            """)
            catalog.write_parquet(str(path / "catalog.parquet"))
            requests = db.sql("""
                SELECT * FROM (VALUES ('a',10,1,-1), ('b',20,1,-1), ('c',50,15,-1))
                AS r(request_id, user_id, anchor_item_id, anchor_view_offset_us)
            """)
            for name in ("requests", "requests_extra"):
                requests.write_parquet(str(path / f"{name}.parquet"))

            # Время ниже в часах до отсечения. Покупатели 10 и 20 запрашивают одну опору.
            events = [
                (10, 1, "view", -1), (10, 9, "view", -2), (10, 8, "favorite", -500),
                (10, 13, "view", -400), (10, 6, "first_text_message", -10),
                (20, 1, "view", -300), (20, 1, "view", -298),
                (20, 2, "view", -600), (20, 2, "view", -599), (20, 3, "view", -400),
                (20, 6, "view", -200), (20, 14, "view", -200), (20, 15, "view", -200),
                (20, 99, "view", -200), (20, 4, "first_text_message", -301),
                (20, 5, "first_text_message", -297), (20, 7, "first_text_message", -274),
                (20, 11, "first_text_message", -273), (20, 12, "first_text_message", -300),
                (30, 1, "view", -2), (30, 3, "view", -300),
                (30, 7, "first_text_message", -1), (30, 11, "first_text_message", 0),
                (40, 4, "first_text_message", -1),
            ]
            db.execute("CREATE TABLE events(user_id INT, item_id INT, event_type VARCHAR, event_time_offset_us BIGINT)")
            db.executemany("INSERT INTO events VALUES (?,?,?,?)", [
                (user, item, kind, t * hour) for user, item, kind, t in events
            ])
            db.table("events").write_parquet(str(path / "history.parquet"))
            dataset = Dataset(db, path)
            a, b, cold = (r for r, _ in dataset.requests())

            views = PeerViews()
            views.prepare(dataset)
            # У 3 два разных зрителя, у 2 один, несмотря на его повторные просмотры.
            self.assertEqual(list(views.neighbors[10, 1]), [3, 2])
            self.assertEqual(views.predict(a, dataset).items[:4], [8, 9, 3, 2])
            self.assertEqual(list(views.neighbors[20, 1]), [3, 9, 13])
            self.assertNotIn((cold.user_id, cold.anchor_item_id), views.neighbors)

            messages = PeerMessages()
            messages.prepare(dataset)
            # По 7 написали двое, в том числе ровно через сутки. По 5 писал один
            # зритель после двух просмотров опоры. Оба дают ему только один голос.
            self.assertEqual(list(messages.neighbors[10, 1]), [7, 5, 11])
            self.assertEqual(messages.predict(a, dataset).items[:4], [8, 9, 7, 5])
            self.assertEqual(messages.predict(b, dataset).items.count(7), 0)
