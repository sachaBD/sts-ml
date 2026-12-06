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

    def build(self, state):
        """{state, view, intents, statuses}: state as a live turn (drawing turn 0 if pre-combat).
        ValueError for a state the simulator cannot build."""
        request = dict(state=state)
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
