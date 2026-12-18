from pathlib import Path

import duckdb

from .holdout import HOUR_US
from .item_graph import build_graph
from .item_stats import build_item_stats


def matches_snapshot(snapshot, cutoff_us, *, graph=False):
    if graph:
        # У старых файлов нельзя отличить полный граф от графа по списку опор.
        if "full_graph" not in snapshot.columns:
            return False
        return snapshot.project("cutoff_us, full_graph").fetchall() == [(cutoff_us, True)]
    return snapshot.project("cutoff_us").fetchall() == [(cutoff_us,)]


def _ready(path, cutoff_us, *, graph=False):
    if not path.is_file():
        return False
    with duckdb.connect(str(path), read_only=True) as db:
        return matches_snapshot(db.table("snapshot"), cutoff_us, graph=graph)


def resolve_snapshots(dataset, graph_path, stats_path):
    """По умолчанию готовим один срез для выдачи и отдельно один для бэктеста."""
    data = dataset.directory
    work = (data.parent if data.name == "data" else data) / "work"
    if dataset.cutoff_us:
        work = work / "backtest"
    hour, remainder = divmod(dataset.cutoff_us, HOUR_US)
    if remainder:
        raise ValueError("Для политики five-anchors нужен срез на границе часа")

    if graph_path is None:
        graph_path = work / "item_graph.duckdb"
        if not _ready(graph_path, dataset.cutoff_us, graph=True):
            build_graph(data, graph_path, cutoff_hour=hour)
    if stats_path is None:
        stats_path = work / "item_stats.duckdb"
        if not _ready(stats_path, dataset.cutoff_us):
            build_item_stats(data, stats_path, cutoff_hour=hour)
    return Path(graph_path), Path(stats_path)
