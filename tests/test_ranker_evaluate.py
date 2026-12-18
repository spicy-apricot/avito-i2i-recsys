from contextlib import redirect_stderr
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb

from recsys.evaluate import DISCOUNTS
from recsys.holdout import DAY_US
from recsys.ranker_evaluate import evaluate_slice, main


class RankerEvaluationTest(unittest.TestCase):
    def test_report_cannot_replace_input_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            parquet = path / "hour_-24.parquet"
            for name in ("hour_-24", "hour_-48", "history", "catalog", "requests", "requests_extra"):
                source = path / f"{name}.parquet"
                source.write_bytes(b"input")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "совпадает с входным"):
                    evaluate_slice(path, parquet, -24, {}, per_request=source)
                self.assertEqual(source.read_bytes(), b"input")

            alias = path / "alias.parquet"
            alias.symlink_to(parquet)
            with self.assertRaisesRegex(ValueError, "совпадает с входным"):
                evaluate_slice(path, parquet, -24, {}, per_request=alias)

            model = path / "model.cbm"
            model.write_bytes(b"model")
            with patch("sys.argv", ["eval", "--model", str(model), "--per-request", str(model)]), \
                    redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                main()
            self.assertIn("совпадает с входным", err.getvalue())
            self.assertEqual(model.read_bytes(), b"model")

    def test_denominators_missed_items_empty_pool_and_tied_scores(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            path = Path(tmp)
            cutoff = -DAY_US
            db.execute("""
                CREATE TABLE events(user_id INTEGER, item_id INTEGER, event_type VARCHAR,
                                    event_time_offset_us BIGINT)
            """)
            db.execute("INSERT INTO events SELECT 99, i, 'favorite', ? FROM range(1, 21) t(i)",
                       [cutoff - DAY_US])
            db.execute("INSERT INTO events SELECT u, 1, 'view', ? FROM range(1, 4) t(u)", [cutoff])
            db.executemany("INSERT INTO events VALUES (?, ?, 'first_text_message', ?)",
                           [(1, 2, cutoff + 1), (1, 13, cutoff + 1),
                            (1, 20, cutoff + 1), (2, 20, cutoff + 1)])
            db.sql("SELECT *, 1 microcat_id, 1 region_id FROM events").write_parquet(
                str(path / "history.parquet"))
            # У первого запроса цели на позициях 1 и 12 и за пределами пула.
            # У второго есть цель и пустой пул. У третьего нет цели.
            parquet = path / "hour_-24.parquet"
            db.sql("""
                SELECT ?::BIGINT cutoff_us, 'v_1_1' request_id, pos + 1 item_id,
                       pos candidate_position, (pos IN (1, 12))::INT AS label
                FROM range(1, 13) t(pos) ORDER BY pos DESC
            """, params=[cutoff]).write_parquet(str(parquet))

            def score(model, frame, *, threads):
                self.assertNotIn("label", frame)
                return frame.candidate_position.isin([2, 12]).astype(float)

            with patch("recsys.ranker_evaluate.score_candidates", side_effect=score):
                report = evaluate_slice(path, parquet, -24, {"model": object()},
                                        per_request=path / "pairs.parquet")
            self.assertEqual((report["requests"], report["requests_with_targets"], report["targets"]),
                             (3, 2, 4))
            base, model = report["methods"]["generator"], report["methods"]["model"]
            self.assertAlmostEqual(base["ndcg10_positive"], 1 / sum(DISCOUNTS[:3]) / 2)
            self.assertAlmostEqual(model["ndcg10_positive"], sum(DISCOUNTS[1:3]) / sum(DISCOUNTS[:3]) / 2)
            self.assertAlmostEqual(model["ndcg10_all"], model["ndcg10_positive"] * 2 / 3)
            self.assertAlmostEqual(base["recall10_positive"], 1 / 6)
            self.assertAlmostEqual(model["recall10_positive"], 1 / 3)
            self.assertAlmostEqual(base["recall100_positive"], 1 / 3)
            self.assertEqual(base["recall100_positive"], model["recall100_positive"])
            pairs = db.read_parquet(str(path / "pairs.parquet"))
            self.assertEqual(pairs.count("*").fetchone(), (4,))
            self.assertEqual(pairs.filter("user_id = 2").project("ndcg10").fetchall(), [(0,), (0,)])

            old = path / "previous.parquet"
            old.hardlink_to(path / "pairs.parquet")
            evaluate_slice(path, parquet, -24, {}, per_request=path / "pairs.parquet")
            self.assertEqual(db.read_parquet(str(old)).count("*").fetchone(), (4,))
            self.assertEqual(db.read_parquet(str(path / "pairs.parquet")).count("*").fetchone(), (2,))
