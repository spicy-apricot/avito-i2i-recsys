from collections import defaultdict
from itertools import chain

from .policy import CANDIDATE_LIMIT, Policy


class FavoritesThenPopular(Policy):
    def prepare(self, dataset):
        self.favorites = defaultdict(dict)
        for user, item, last_time in dataset.rows("""
            SELECT user_id, item_id, max(event_time_offset_us) AS last_time
            FROM history SEMI JOIN requests_extra USING (user_id)
            WHERE event_type = 'favorite' GROUP BY user_id, item_id
            ORDER BY user_id, last_time DESC, item_id
        """):
            self.favorites[user][item] = last_time

        # Запас на опору и все прежние контакты самого активного покупателя.
        max_contacts = max(map(len, dataset.contacts.values()), default=0)
        self.popular = {}
        week_us = 7 * 24 * 60 * 60 * 1_000_000
        for microcat, region, items in dataset.rows("""
            WITH messages AS (
                SELECT item_id, count(DISTINCT user_id) AS buyers FROM history
                WHERE event_type = 'first_text_message' AND event_time_offset_us >= ?
                GROUP BY item_id
            ), ordered AS (
                SELECT c.microcat_id, c.region_id, c.item_id,
                       row_number() OVER (
                           PARTITION BY c.microcat_id, c.region_id
                           ORDER BY coalesce(m.buyers, 0) DESC, c.item_id
                       ) AS position
                FROM catalog c LEFT JOIN messages m USING (item_id)
                WHERE c.region_id IS NOT NULL
            )
            SELECT microcat_id, region_id, list(item_id ORDER BY position)
            FROM ordered WHERE position <= ? GROUP BY microcat_id, region_id
        """, [dataset.cutoff_us - week_us, CANDIDATE_LIMIT + 1 + max_contacts]):
            self.popular[microcat, region] = items

    def generate_candidates(self, request):
        favorites = self.favorites.get(request.user_id, {})
        count = CANDIDATE_LIMIT + 1 + len(request.contacted)
        return chain(favorites, self.popular[request.group][:count])

    def rank(self, request, candidates):
        favorites = self.favorites.get(request.user_id, {})
        saved = []
        popular = []
        for item in candidates:
            if item in favorites:
                saved.append(item)
            else:
                popular.append(item)  # Уже упорядочены по популярности группы.
        saved.sort(key=lambda item: (-favorites[item], item))
        return saved + popular
