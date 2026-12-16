from collections import defaultdict
from itertools import chain

from .baseline import FavoritesThenPopular, WEEK_US


class FavoritesViewsPopular(FavoritesThenPopular):
    def prepare(self, dataset):
        super().prepare(dataset)
        self.views = defaultdict(list)
        for user, item in dataset.rows("""
            SELECT user_id, item_id FROM history SEMI JOIN requests_extra USING (user_id)
            WHERE event_type = 'view' AND event_time_offset_us >= ?
            GROUP BY user_id, item_id
            ORDER BY user_id, max(event_time_offset_us) DESC, item_id
        """, [dataset.cutoff_us - WEEK_US]):
            self.views[user].append(item)

    def personal_candidates(self, request):
        favorites = super().personal_candidates(request)
        return chain(favorites, self.views.get(request.user_id, ()))
