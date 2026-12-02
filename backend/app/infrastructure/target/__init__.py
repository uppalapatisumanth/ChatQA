from backend.app.infrastructure.target.base import TargetAdapter
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.external_adapter import ExternalTargetAdapter

__all__ = [
    "TargetAdapter",
    "PlaywrightAdapter",
    "PageObserver",
    "ExternalTargetAdapter",
]
