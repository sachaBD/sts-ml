"""JSON-lines client for the native combat bridge."""
from contextlib import contextmanager
import json
import subprocess
from threading import Timer


def exchange(proc, command):
    proc.stdin.write(json.dumps(command) + '\n')
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f'bridge exited ({proc.poll()})')
    return json.loads(line)


@contextmanager
def bridge_process(command):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        timer = Timer(60, proc.kill)
        timer.start()
        try:
            yield proc
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.terminate()
