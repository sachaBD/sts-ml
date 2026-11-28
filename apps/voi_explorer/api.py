"""Native entry point for agents inspecting a VOI decision."""
from pathlib import Path

from apps.voi_combat.client import bridge_process, exchange

from .inspection import inspect


def inspect_decision(start, *, model, moves=(), settings=None, detail='summary',
                     bridge='build/main/apps/voi_combat/voi_combat_bridge'):
    """Replay explicit action IDs from a fight start, then inspect without committing the recommendation.

    IDs are legal-action indices at their respective decision; forced actions are handled by the bridge.
    The returned dictionary is JSON-serializable. A terminal position raises ValueError.
    """
    checkpoint = str(Path(model).resolve())
    with bridge_process([str(Path(bridge).resolve()), checkpoint, '--trace']) as proc:
        root = exchange(proc, start)
        for move in moves:
            if 'win' in root or type(move) is not int or not 0 <= move < len(root['actions']):
                raise ValueError(f'Invalid action ID: {move!r}')
            root = exchange(proc, {'play': move})
        probes = inspect(root, settings, checkpoint=checkpoint, backend='onnx-native-cpu', detail=detail)
        try:
            command = next(probes)
            while True:
                command = probes.send(exchange(proc, command))
        except StopIteration as done:
            return done.value
