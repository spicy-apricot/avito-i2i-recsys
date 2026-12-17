from array import array
from itertools import chain

from .holdout import DAY_US
from .policy import CANDIDATE_LIMIT
from .recent_views import FavoritesViewsPopular


class PeerViews(FavoritesViewsPopular):
    """После личных просмотров предлагаем объявления других зрителей опоры."""

    event_type = "view"

    def prepare(self, dataset):
        super().prepare(dataset)
        db = dataset.db
        messages = self.event_type == "first_text_message"
        # Для совместных просмотров достаточно одной строки на зрителя и товар.
        # Для переходов к сообщению нужно сохранить время каждого просмотра.
        time = "h.event_time_offset_us" if messages else "0"
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE peer_viewers AS
            SELECT DISTINCT r.user_id AS buyer, r.anchor_item_id, h.user_id AS viewer,
                   c.microcat_id, c.region_id, {time} AS viewed_at,
                   hash(c.microcat_id, c.region_id) % 64 AS batch
            FROM requests_extra r
            JOIN history h ON h.item_id = r.anchor_item_id AND h.user_id != r.user_id
            JOIN catalog c ON c.item_id = r.anchor_item_id
            WHERE h.event_type = 'view'
            ORDER BY batch
        """)
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE peer_actions AS
            SELECT DISTINCT h.user_id AS viewer, h.item_id, c.microcat_id, c.region_id,
                   {time} AS acted_at, hash(c.microcat_id, c.region_id) % 64 AS batch
            FROM history h JOIN catalog c USING (item_id)
            WHERE h.event_type = ? AND c.region_id IS NOT NULL
            ORDER BY batch
        """, [self.event_type])
        db.execute("""
            CREATE OR REPLACE TEMP TABLE peer_contacts AS
            SELECT DISTINCT user_id AS buyer, item_id FROM history
            WHERE event_type = 'first_text_message'
        """)

        self.neighbors = {}
        # Считаем группы частями, чтобы промежуточные пары помещались в DuckDB.
        batches = db.sql("SELECT DISTINCT batch FROM peer_viewers ORDER BY batch").fetchall()
        delay = "AND a.acted_at > v.viewed_at AND a.acted_at <= v.viewed_at + ?" if messages else ""
        votes = "count(DISTINCT viewer)" if messages else "count(*)"
        for (batch,) in batches:
            rows = dataset.rows(f"""
                WITH scores AS (
                    SELECT v.buyer, v.anchor_item_id, a.item_id, {votes} AS votes
                    FROM peer_viewers v JOIN peer_actions a USING (viewer, microcat_id, region_id)
                    WHERE v.batch = ? AND a.batch = ? AND a.item_id != v.anchor_item_id {delay}
                    GROUP BY v.buyer, v.anchor_item_id, a.item_id
                ), top_neighbors AS (
                    SELECT * FROM scores ANTI JOIN peer_contacts USING (buyer, item_id)
                    QUALIFY row_number() OVER (
                        PARTITION BY buyer, anchor_item_id ORDER BY votes DESC, item_id
                    ) <= ?
                )
                SELECT buyer, anchor_item_id, list(item_id ORDER BY votes DESC, item_id)
                FROM top_neighbors GROUP BY buyer, anchor_item_id
            """, [batch, batch] + ([DAY_US] if messages else []) + [CANDIDATE_LIMIT])
            for buyer, anchor, items in rows:
                self.neighbors[buyer, anchor] = array("i", items)

    def personal_candidates(self, request):
        neighbors = self.neighbors.get((request.user_id, request.anchor_item_id), ())
        return chain(super().personal_candidates(request), neighbors)


class PeerMessages(PeerViews):
    """Другие зрители впервые написали по кандидату в течение суток после просмотра опоры."""

    event_type = "first_text_message"
