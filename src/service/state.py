from dataclasses import dataclass
from typing import Callable


@dataclass
class ServiceState:
    lookup: Callable[[str, int], tuple[str, ...]] | None = None

    @property
    def is_ready(self) -> bool:
        return self.lookup is not None
