import asyncio
import threading
from typing import Callable, TypeVar

from starlette.concurrency import run_in_threadpool

from service.errors import RequestTimedOut, ServiceOverloaded

Result = TypeVar("Result")


class LoadGuard:
    def __init__(self, max_concurrent: int, timeout_seconds: float, retry_after_seconds: int):
        self.max_concurrent = max_concurrent
        self.timeout_seconds = timeout_seconds
        self.retry_after_seconds = retry_after_seconds
        self.running = 0
        self.lock = threading.Lock()

    def try_start(self) -> bool:
        with self.lock:
            if self.running >= self.max_concurrent:
                return False
            self.running += 1
            return True

    def finish(self) -> None:
        with self.lock:
            self.running -= 1

    async def run(self, work: Callable[[], Result]) -> Result:
        if not self.try_start():
            raise ServiceOverloaded(self.retry_after_seconds)

        def run_then_finish() -> Result:
            try:
                return work()
            finally:
                self.finish()

        try:
            return await asyncio.wait_for(run_in_threadpool(run_then_finish), timeout=self.timeout_seconds)
        except asyncio.TimeoutError:
            raise RequestTimedOut(self.timeout_seconds)
