from collections import defaultdict


HOUR_US = 60 * 60 * 1_000_000
DAY_US = 24 * HOUR_US


def open_snapshot(db, directory, cutoff_us):
    """Открыть историю и каталог на момент среза, включая события на границе."""
    if cutoff_us > 0:
        raise ValueError("Срез должен быть не позже момента сбора данных (0)")
    events = db.read_parquet(str(directory / "history.parquet"))
    events.filter(f"event_time_offset_us <= {cutoff_us}").create_view("history")
    if cutoff_us == 0:
        catalog = db.read_parquet(str(directory / "catalog.parquet"))
        if "location_id" not in catalog.columns:
            catalog = catalog.project("*, NULL::INTEGER AS location_id")
        catalog.create_view("catalog")
    else:
        build_catalog(db)


def build_catalog(db):
    """Восстановить группу объявления по последнему событию в history."""
    location = "location_id" if "location_id" in db.table("history").columns else "NULL::INTEGER"
    db.execute(f"""
        CREATE TEMP TABLE catalog AS
        WITH last_seen AS (
            SELECT item_id, max(struct_pack(time_us := event_time_offset_us,
                microcat := microcat_id, region := region_id,
                has_location := {location} IS NOT NULL, location := {location})) AS last_event
            FROM history GROUP BY item_id
        )
        SELECT item_id, last_event.microcat AS microcat_id, last_event.region AS region_id,
               last_event.location AS location_id
        FROM last_seen WHERE last_event.region IS NOT NULL
    """)


def build_holdout_requests(db, cutoff_us, window_us=6 * HOUR_US):
    """Взять последний просмотр покупателя в группе за окно перед срезом."""
    db.execute("""
        CREATE TEMP TABLE requests_extra AS
        SELECT 'v_' || h.user_id || '_' || h.item_id AS request_id,
               h.user_id, h.item_id AS anchor_item_id, h.event_time_offset_us AS anchor_view_offset_us
        FROM history h JOIN catalog c USING (item_id)
        WHERE h.event_type = 'view' AND h.event_time_offset_us > ?
        QUALIFY row_number() OVER (
            PARTITION BY h.user_id, c.microcat_id, c.region_id
            ORDER BY h.event_time_offset_us DESC, h.item_id
        ) = 1
    """, [cutoff_us - window_us])
    db.execute("CREATE TEMP VIEW requests AS SELECT * FROM requests_extra")


def build_holdout(db, cutoff_us):
    """Восстановить каталог и запросы из уже отобранной истории."""
    build_catalog(db)
    build_holdout_requests(db, cutoff_us)


def load_targets(dataset, directory):
    """Допустимые объявления, которым покупатель впервые написал в следующие сутки."""
    events = dataset.db.read_parquet(str(directory / "history.parquet"))
    start = dataset.cutoff_us
    messages = events.filter(
        f"event_type = 'first_text_message' AND event_time_offset_us > {start} "
        f"AND event_time_offset_us <= {start + DAY_US}"
    ).project("user_id, item_id").distinct()
    by_user = defaultdict(set)
    for user, item in messages.fetchall():
        by_user[user].add(item)

    targets = {}
    for request, _ in dataset.requests():
        items = set(dataset.eligible(request, by_user.get(request.user_id, ())))
        if items:
            targets[request.request_id] = items
    return targets
