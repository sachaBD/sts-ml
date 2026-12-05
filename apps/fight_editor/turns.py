"""Player turns built on fight starts by the native fight_editor_turn process (turn_builder.cpp)."""
import json
import os
from pathlib import Path
import subprocess
import threading

EXECUTABLE = Path(__file__).resolve().parents[2] / 'build' / os.environ.get('STSRL_BUILD_DIR', 'main') / 'apps/fight_editor/fight_editor_turn'


class TurnBuilder:
    """One fight_editor_turn process, started on first use."""

    def __init__(self, executable=EXECUTABLE):
        self.executable, self.process, self.lock = Path(executable), None, threading.Lock()

    def build(self, start, turn=None):
        """{turn, view, intents}: start's first turn as drawn, or with turn's fields in place of the drawn ones.
        ValueError for a turn the fight cannot hold."""
        request = dict(start=start) if turn is None else dict(start=start, turn=turn)
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self.process = subprocess.Popen([str(self.executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                text=True)
            self.process.stdin.write(json.dumps(request) + '\n')
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'{self.executable.name} exited with {self.process.wait()}')
        reply = json.loads(line)
        if 'error' in reply:
            raise ValueError(reply['error'])
        return reply
