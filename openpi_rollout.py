"""OpenPI inference client for the PiperX MuJoCo rollout."""
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np


ACTION_HORIZON = 50
DEFAULT_EXECUTE_STEPS = 10


@contextmanager
def piperx_openpi_policy(checkpoint, expected_contract, port, execute_steps=DEFAULT_EXECUTE_STEPS):
    if not 1 <= execute_steps <= ACTION_HORIZON:
        raise ValueError(f"OpenPI execute steps must be between 1 and {ACTION_HORIZON}.")
    try:
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect
    except ImportError as error:
        raise RuntimeError("Use the OpenPI PiperX rollout launcher to load the client dependencies.") from error

    with connect(
        f"ws://127.0.0.1:{port}", compression=None, proxy=None,
        open_timeout=10, close_timeout=5, max_size=2_000_000,
    ) as connection:
        metadata = msgpack_numpy.unpackb(connection.recv(timeout=10))
        if metadata.get("integration") != expected_contract:
            raise ValueError("OpenPI server uses a different PiperX observation/action or scene contract.")
        if Path(metadata["checkpoint"]) != Path(checkpoint).resolve():
            raise ValueError(f"OpenPI server loaded {metadata['checkpoint']}; expected {checkpoint}.")
        action_buffer = deque()

        def select_action(agent, wrist, state, task):
            if not action_buffer:
                connection.send(msgpack_numpy.packb({
                    "observation/image": agent,
                    "observation/wrist_image": wrist,
                    "observation/state": np.asarray(state, dtype=np.float32),
                    "prompt": task,
                }))
                response = connection.recv(timeout=180)
                if isinstance(response, str):
                    raise RuntimeError(f"OpenPI inference failed: {response}")
                actions = np.asarray(msgpack_numpy.unpackb(response)["actions"])
                expected_shape = (ACTION_HORIZON, 7)
                if actions.shape != expected_shape or not np.isfinite(actions).all():
                    raise ValueError(f"Expected finite OpenPI actions of shape {expected_shape}, got {actions.shape}.")
                action_buffer.extend(actions[:execute_steps])
            return action_buffer.popleft()

        yield select_action
