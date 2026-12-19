import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from recsys.holdout import DAY_US
from recsys.ranker import FEATURES, fit_ranker, load_ranker, save_ranker, score_candidates
from recsys.train_ranker import training_hours


class RankerTest(unittest.TestCase):
    def test_training_windows_end_before_validation_labels(self):
        windows = [training_hours(size, -24) for size in (2, 10, 24)]
        self.assertEqual([(w[0], w[-1]) for w in windows], [(-49, -48), (-57, -48), (-71, -48)])
        self.assertEqual(windows[2][-10:], windows[1])
        self.assertEqual(windows[1][-2:], windows[0])
        self.assertEqual(training_hours(2, -48)[-1] + 24, -48)
        with self.assertRaises(ValueError):
            training_hours(1, -23)

    def test_training_sample_and_saved_model(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            ids = np.arange(6000)
            rows = pd.DataFrame({name: ids % 7 for name in FEATURES})
            rows["item_id"] = ids
            rows["request_id"] = pd.Series((ids // 100).astype(str), dtype=object)
            rows["candidate_position"] = ids % 100 + 1
            rows["label"] = (rows.candidate_position <= 2).astype(int)
            rows["location_id"] = rows.location_id.astype("Int32")
            rows.loc[::5, "location_id"] = pd.NA
            rows.loc[::3, "graph_best_position"] = np.nan

            paths, samples = [], []
            for hour in (-49, -48):
                rows["cutoff_us"] = hour * 3_600_000_000
                path = Path(tmp) / f"hour_{hour}.parquet"
                db.from_df(rows).write_parquet(str(path))
                paths.append(path)
                sample = Path(tmp) / f"sample_{hour}.parquet"
                db.read_parquet(str(path)).filter("""
                    label = 1 OR hash(cutoff_us, request_id, item_id) % 100 = 0
                """).write_parquet(str(sample))
                samples.append(sample)

            model, counts = fit_ranker(paths, threads=1)
            self.assertEqual(counts["positive_rows"], 240)
            expected_rows = db.read_parquet(list(map(str, samples))).count("*").fetchone()[0]
            self.assertEqual(counts["train_rows"], expected_rows)

            # Порядок файлов и наличие нулей за пределами выборки не влияют на обучение.
            reference, _ = fit_ranker(samples[::-1], threads=1)
            candidates = rows.loc[:9, list(FEATURES)].copy()
            candidates.loc[1, "location_id"] = 9999
            scores = score_candidates(model, candidates, threads=1)
            self.assertTrue(np.all(np.isfinite(scores)))
            np.testing.assert_allclose(scores, score_candidates(reference, candidates, threads=1))
            output = Path(tmp) / "model.cbm"
            save_ranker(model, output)
            np.testing.assert_allclose(scores, score_candidates(load_ranker(output), candidates, threads=1))
            self.assertEqual(load_ranker(output, cutoff_us=-DAY_US).tree_count_, 250)
            self.assertEqual(load_ranker(output, cutoff_us=0).tree_count_, 250)
            with self.assertRaisesRegex(ValueError, "ещё не были доступны"):
                load_ranker(output, cutoff_us=-DAY_US - 1)
            del model.get_metadata()["labels_available_us"]
            save_ranker(model, output)
            with self.assertRaisesRegex(ValueError, "нет корректной границы"):
                load_ranker(output, cutoff_us=-DAY_US)
            self.assertEqual(load_ranker(output).tree_count_, 250)
