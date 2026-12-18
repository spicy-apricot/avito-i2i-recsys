from .baseline import FavoritesThenPopular
from .five_anchors import FiveAnchors
from .peers import PeerMessages, PeerViews
from .recent_views import FavoritesViewsPopular


POLICIES = {
    "baseline": FavoritesThenPopular,
    "views": FavoritesViewsPopular,
    "peer-views": PeerViews,
    "peer-messages": PeerMessages,
    "five-anchors": FiveAnchors,
}
