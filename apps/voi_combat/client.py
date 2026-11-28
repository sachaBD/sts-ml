"""JSON-lines client for the native combat bridge."""
import json


def exchange(proc, command):
    proc.stdin.write(json.dumps(command) + '\n')
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f'bridge exited ({proc.poll()})')
    return json.loads(line)
