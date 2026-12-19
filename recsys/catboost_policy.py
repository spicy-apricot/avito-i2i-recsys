from pathlib import Path

import numpy as np

from .candidate_features import feature_source
from .candidate_rows import collect_candidates
from .five_anchor_snapshots import resolve_snapshots
from .five_anchors import FiveAnchors
from .policy import Policy
from .ranker import FEATURES, load_ranker, score_candidates


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "catboost_10h_until_-48.cbm"
BATCH_VECTORS = 32  # DuckDB отдаёт до 2048 строк на вектор.


class CatBoostPolicy(Policy):
    def __init__(self, model_path=DEFAULT_MODEL, graph_path=None, stats_path=None):
        self.model_path = model_path
        self.graph_path = graph_path
        self.stats_path = stats_path

    def prepare(self, dataset):
        model = load_ranker(self.model_path, cutoff_us=dataset.cutoff_us)
        graph, stats = resolve_snapshots(dataset, self.graph_path, self.stats_path)
        generator = FiveAnchors(graph, stats)
        generator.prepare(dataset)
        collect_candidates(dataset, generator)
        del generator

        # Храним только ID и балл каждого кандидата. У каждого запроса свой
        # отрезок в массивах, кандидаты внутри идут в порядке генератора.
        self.offsets = {}
        size = 0
        for request_id, count in dataset.rows("""
            SELECT request_id, count(*) FROM candidate_rows GROUP BY request_id
        """):
            self.offsets[request_id] = slice(size, size + count)
            size += count
        self.items = np.empty(size, dtype=np.int32)
        self.scores = np.empty(size, dtype=np.float64)

        db = dataset.db
        with feature_source(dataset, stats) as feature_rows:
            rows = feature_rows(db.table("candidate_rows"))
            rows.project(", ".join(("request_id", "item_id", *FEATURES))).create_view("ranker_features")
            try:
                db.execute("SELECT * FROM ranker_features")
                while not (batch := db.fetch_df_chunk(BATCH_VECTORS)).empty:
                    starts = [self.offsets[key].start for key in batch.request_id]
                    indices = np.asarray(starts) + batch.candidate_position.to_numpy() - 1
                    self.items[indices] = batch.item_id
                    self.scores[indices] = score_candidates(model, batch)
            finally:
                db.execute("DROP VIEW ranker_features")
        db.execute("DROP TABLE candidate_rows")

    def generate_candidates(self, request):
        positions = self.offsets.get(request.request_id)
        return [] if positions is None else self.items[positions].tolist()

    def rank(self, request, candidates):
        positions = self.offsets.get(request.request_id)
        if positions is None:
            return []
        scores = dict(zip(self.items[positions].tolist(), self.scores[positions].tolist()))
        # При равенстве баллов sorted сохраняет входной порядок генератора.
        return sorted(candidates, key=scores.__getitem__, reverse=True)
