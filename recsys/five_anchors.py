from collections import defaultdict
from itertools import islice
from typing import NamedTuple

from .five_anchor_data import prepare_data
from .five_anchor_snapshots import resolve_snapshots
from .holdout import DAY_US
from .item_graph import other_viewers_neighbors
from .policy import Policy


ANCHOR_WEIGHTS = (1.0, 0.75, 0.55, 0.40, 0.30)


class GraphFeatures(NamedTuple):
    best_position: int
    anchor_count: int


class FiveAnchors(Policy):
    def __init__(self, graph_path=None, stats_path=None):
        self.graph_path = graph_path
        self.stats_path = stats_path

    def prepare(self, dataset):
        graph, stats = resolve_snapshots(dataset, self.graph_path, self.stats_path)
        self.data = prepare_data(dataset, graph, stats)
        self.week_start = dataset.cutoff_us - 7 * DAY_US

    def _graph_positions(self, request):
        """Для каждой опоры вернуть позиции её допустимых соседей, начиная с 1."""
        key = (request.user_id, *request.group)
        views = self.data.views.get(key, ())
        viewed_items = {item for item, _ in views}
        anchor = request.anchor_item_id
        other_anchors = (item for item, _ in views if item != anchor)
        seeds = [anchor, *islice(other_anchors, len(ANCHOR_WEIGHTS) - 1)]
        for weight, seed in zip(ANCHOR_WEIGHTS, seeds):
            edges = self.data.neighbors.get(seed, ())
            neighbors = other_viewers_neighbors(edges, seed, viewed_items)
            items = (item for item, _ in neighbors if item != anchor and item not in request.contacted)
            for position, item in enumerate(items, start=1):
                yield item, position, weight

    def graph_features(self, request):
        """Признаки объявления для ранкера. Считаем только по запросу."""
        features = {}
        for item, position, _ in self._graph_positions(request):
            previous = features.get(item)
            if previous is None:
                features[item] = GraphFeatures(position, 1)
            else:
                features[item] = GraphFeatures(min(position, previous.best_position),
                                               previous.anchor_count + 1)
        return features

    def generate_candidates(self, request):
        key = (request.user_id, *request.group)
        yield from self.data.favorites.get(key, ())
        for item, last_view in self.data.views.get(key, ()):
            if last_view <= self.week_start:
                break
            yield item

        scores = defaultdict(float)
        for item, position, weight in self._graph_positions(request):
            scores[item] += weight / (10 + position)
        yield from sorted(scores, key=lambda item: (-scores[item], item))

        location = self.data.locations.get(request.anchor_item_id)
        yield from self.data.local.get((*request.group, location), ())
        yield from self.data.regional.get(request.group, ())

    def rank(self, request, candidates):
        return candidates
