from array import array
from contextlib import contextmanager
from dataclasses import dataclass

from .five_anchor_snapshots import matches_snapshot
from .policy import CANDIDATE_LIMIT


class ItemPairs:
    """ID и числа хранятся в массивах, чтобы миллионы пар помещались в память."""

    __slots__ = ("items", "values")

    def __init__(self, items, values, value_type):
        self.items = array("i", items)
        self.values = array(value_type, values)

    def __iter__(self):
        return zip(self.items, self.values)


@dataclass
class FiveAnchorData:
    favorites: dict
    views: dict
    neighbors: dict
    locations: dict
    local: dict
    regional: dict


@contextmanager
def _snapshot(dataset, path, alias):
    # ATTACH в DuckDB принимает строковый литерал. Открываем только для чтения.
    filename = str(path).replace("'", "''")
    db = dataset.db
    db.execute(f"ATTACH '{filename}' AS {alias} (READ_ONLY)")
    try:
        graph = alias == "five_graph"
        if not matches_snapshot(db.table(f"{alias}.snapshot"), dataset.cutoff_us, graph=graph):
            artifact = "полный граф без --anchors" if graph else "статистику объявлений"
            raise ValueError(f"{path}: пересоберите {artifact} на срез {dataset.cutoff_us} мкс")
        yield
    finally:
        db.execute(f"DETACH {alias}")


def _personal_history(dataset):
    favorites = {}
    views = {}
    seeds = set()
    for user, microcat, region, saved, items, times in dataset.rows("""
        WITH request_groups AS (
            SELECT DISTINCT r.user_id, c.microcat_id, c.region_id
            FROM requests_extra r JOIN catalog c ON c.item_id = r.anchor_item_id
        ), actions AS (
            SELECT h.user_id, c.microcat_id, c.region_id, h.item_id,
                   max(event_time_offset_us) FILTER (WHERE event_type = 'favorite') AS saved_at,
                   max(event_time_offset_us) FILTER (WHERE event_type = 'view') AS viewed_at
            FROM history h JOIN catalog c USING (item_id)
            SEMI JOIN request_groups r ON r.user_id = h.user_id
                AND r.microcat_id = c.microcat_id AND r.region_id = c.region_id
            WHERE event_type IN ('view', 'favorite')
            GROUP BY h.user_id, c.microcat_id, c.region_id, h.item_id
        )
        SELECT user_id, microcat_id, region_id,
               list(item_id ORDER BY saved_at DESC, item_id) FILTER (WHERE saved_at IS NOT NULL),
               list(item_id ORDER BY viewed_at DESC, item_id) FILTER (WHERE viewed_at IS NOT NULL),
               list(viewed_at ORDER BY viewed_at DESC, item_id) FILTER (WHERE viewed_at IS NOT NULL)
        FROM actions GROUP BY user_id, microcat_id, region_id
    """):
        key = (user, microcat, region)
        if saved:
            favorites[key] = array("i", saved)
        if items:
            views[key] = ItemPairs(items, times, "q")
            # Для четырёх дополнительных опор хватает первых пяти просмотров:
            # среди них может оказаться исходное объявление запроса.
            seeds.update(items[:5])
    return favorites, views, seeds


def _load_graph(dataset, seeds):
    neighbors = {}
    for item, ids, votes in dataset.rows("""
        SELECT item_id, list_transform(neighbors, n -> n.item_id),
               list_transform(neighbors, n -> n.common_viewers)
        FROM five_graph.item_graph
        SEMI JOIN (SELECT unnest(?::INTEGER[]) AS item_id) USING (item_id)
    """, [list(seeds)]):
        neighbors[item] = ItemPairs(ids, votes, "i")
    return neighbors


def prepare_data(dataset, graph_path, stats_path):
    """Загрузить личную историю, соседей и списки популярности для всей пачки."""
    with _snapshot(dataset, graph_path, "five_graph"), _snapshot(dataset, stats_path, "five_stats"):
        locations = dict(dataset.rows("""
            SELECT item_id, location_id FROM catalog
            SEMI JOIN requests_extra r ON r.anchor_item_id = catalog.item_id
        """))
        favorites, views, seeds = _personal_history(dataset)
        seeds.update(locations)
        neighbors = _load_graph(dataset, seeds)

        # В первых 100 допустимых позициях могут помешать опора и прежние контакты.
        # Пересечения с уже добавленными источниками тоже входят в эту сотню.
        limit = CANDIDATE_LIMIT + 1 + max(map(len, dataset.contacts.values()), default=0)
        local = {}
        for microcat, region, location, items in dataset.rows("""
            SELECT microcat_id, region_id, location_id, list(item_id ORDER BY local_rank)
            FROM five_stats.item_stats WHERE local_rank <= ?
            GROUP BY microcat_id, region_id, location_id
        """, [limit]):
            local[microcat, region, location] = array("i", items)
        regional = {}
        for microcat, region, items in dataset.rows("""
            SELECT microcat_id, region_id, list(item_id ORDER BY regional_rank)
            FROM five_stats.item_stats WHERE regional_rank <= ?
            GROUP BY microcat_id, region_id
        """, [limit]):
            regional[microcat, region] = array("i", items)
    return FiveAnchorData(favorites, views, neighbors, locations, local, regional)
