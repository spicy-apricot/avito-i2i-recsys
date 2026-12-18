from array import array
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import duckdb

from .holdout import HOUR_US, build_holdout_requests, open_snapshot


@dataclass(frozen=True)
class Request:
    request_id: str
    user_id: int
    anchor_item_id: int
    anchor_view_offset_us: int
    group: tuple[int, int]  # (microcat_id, region_id) опоры в каталоге
    contacted: frozenset[int]


class Dataset:
    def __init__(self, db: duckdb.DuckDBPyConnection, directory: Path, *, cutoff_us: int = 0,
                 request_window_us: int = 6 * HOUR_US):
        self.db = db
        self.directory = directory
        self.cutoff_us = cutoff_us
        open_snapshot(db, directory, cutoff_us)
        if cutoff_us == 0:
            for name in ("requests", "requests_extra"):
                db.read_parquet(str(directory / f"{name}.parquet")).create_view(name)
        else:
            build_holdout_requests(db, cutoff_us, request_window_us)

        # В каталоге 18,7 млн объявлений. В массиве один ID занимает 4 байта.
        self.group_items = {}
        groups = db.sql("""
            SELECT microcat_id, region_id, list(item_id ORDER BY item_id)
            FROM catalog WHERE region_id IS NOT NULL GROUP BY microcat_id, region_id
        """)
        while row := groups.fetchone():
            microcat, region, items = row
            self.group_items[microcat, region] = array("i", items)

        # Запрет следует за парой покупатель–объявление даже при смене региона.
        self.contacts = {}
        for user, items in self.rows("""
            SELECT user_id, list(DISTINCT item_id) FROM history
            SEMI JOIN requests_extra USING (user_id)
            WHERE event_type = 'first_text_message' GROUP BY user_id
        """):
            self.contacts[user] = frozenset(items)

    def rows(self, sql, params=None):
        result = self.db.sql(sql, params=params)
        while batch := result.fetchmany(4096):
            yield from batch

    def requests(self):
        """Перебирает расширенный набор и отмечает запросы из основного."""
        for row in self.rows("""
            SELECT r.request_id, r.user_id, r.anchor_item_id, r.anchor_view_offset_us,
                   c.microcat_id, c.region_id, p.request_id IS NOT NULL AS in_primary
            FROM requests_extra r
            LEFT JOIN catalog c ON c.item_id = r.anchor_item_id
            LEFT JOIN requests p USING (request_id)
            ORDER BY r.request_id
        """):
            req, user, anchor, time_us, microcat, region, in_primary = row
            if microcat is None or region is None:
                raise ValueError(f"Неизвестна группа опорного объявления в {req}")
            contacted = self.contacts.get(user, frozenset())
            request = Request(req, user, anchor, time_us, (microcat, region), contacted)
            yield request, in_primary

    def eligible(self, request, candidates):
        items = self.group_items[request.group]
        seen = {request.anchor_item_id}
        for item in candidates:
            if item in seen or item in request.contacted:
                continue
            pos = bisect_left(items, item)
            if pos < len(items) and items[pos] == item:
                seen.add(item)
                yield item
