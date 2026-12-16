"""Minimal GR00T ZMQ client for the LeRobot-only runtime."""

from __future__ import annotations

import io

import msgpack
import numpy as np
import zmq


class PolicyClient:
    """Call a GR00T inference server without importing model dependencies."""

    def __init__(self, host: str, port: int, timeout_ms: int = 30_000):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.socket.connect(f"tcp://{host}:{port}")

    @staticmethod
    def _encode(value):
        if isinstance(value, np.ndarray):
            output = io.BytesIO()
            np.save(output, value, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": output.getvalue()}
        raise TypeError(f"Unsupported payload type: {type(value)!r}")

    @staticmethod
    def _decode(value):
        if "__ndarray_class__" in value:
            return np.load(io.BytesIO(value["as_npy"]), allow_pickle=False)
        return value

    def call(self, endpoint: str, data: dict | None = None) -> dict:
        request = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        payload = msgpack.packb(request, default=self._encode)
        try:
            self.socket.send(payload)
            response = msgpack.unpackb(
                self.socket.recv(), object_hook=self._decode, raw=False
            )
        except zmq.Again as error:
            raise TimeoutError(
                f"GR00T server request timed out: {endpoint}"
            ) from error
        if "error" in response:
            raise RuntimeError(f"GR00T server error: {response['error']}")
        return response

    def ping(self) -> bool:
        return self.call("ping").get("status") == "ok"

    def get_action(self, observation: dict) -> dict:
        return self.call("get_action", observation)

    def close(self) -> None:
        self.socket.close(linger=0)
        self.context.term()

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.close()

