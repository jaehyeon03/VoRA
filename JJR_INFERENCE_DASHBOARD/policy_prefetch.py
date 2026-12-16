"""Keep policy inference off the motor command thread."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event


def prefetch_offset(horizon: int, prediction_length: int) -> int:
    """Steps between a mid-chunk observation and the next chunk boundary."""
    if horizon < 1 or prediction_length < horizon:
        raise ValueError("정책 action 길이가 실행 horizon보다 짧습니다.")
    return min(horizon // 2, prediction_length - horizon)


def align_prediction(prediction, offset: int, horizon: int):
    """Select actions aligned with the future chunk's first motor command."""
    if offset < 0 or horizon < 1 or len(prediction) < offset + horizon:
        raise ValueError("정책 action 길이가 비동기 실행 범위보다 짧습니다.")
    return prediction[offset:]


class PolicyPrefetcher:
    def __init__(self, client_factory):
        self._client_factory = client_factory
        self._client = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jjr-policy")

    def _query(self, observation):
        if self._client is None:
            self._client = self._client_factory()
        started = time.perf_counter()
        response = self._client.get_action(observation)
        return response, time.perf_counter() - started

    def submit(self, observation) -> Future:
        return self._executor.submit(self._query, observation)

    @staticmethod
    def wait(future: Future, stop_event: Event):
        while not future.done():
            if stop_event.wait(0.02):
                raise InterruptedError("정책 응답 대기 중 중지됨")
        if stop_event.is_set():
            raise InterruptedError("정책 응답 대기 중 중지됨")
        return future.result()

    def close(self):
        def close_client():
            if self._client is not None:
                self._client.close()

        self._executor.submit(close_client)
        # A pending request still has the PolicyClient's bounded socket timeout.
        self._executor.shutdown(wait=False)
