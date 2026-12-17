from .baseline import FavoritesThenPopular
from .peers import PeerMessages, PeerViews
from .recent_views import FavoritesViewsPopular


POLICIES = {
    "baseline": FavoritesThenPopular,
    "views": FavoritesViewsPopular,
    "peer-views": PeerViews,
    "peer-messages": PeerMessages,
}
