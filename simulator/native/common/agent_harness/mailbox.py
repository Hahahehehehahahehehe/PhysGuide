"""File/RPC boundary for a live model; waiting never advances simulation."""
import hashlib
import json
from pathlib import Path
import re
import time


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    temporary.replace(path)


def serve(harness, directory, *, score_callback=None, timeout_s=1800., poll_s=.1):
    """Only the optional evaluator callback can read private task state."""
    directory = Path(directory)
    inbox, replies = directory/'commands', directory/'responses'
    inbox.mkdir(parents=True, exist_ok=True); replies.mkdir(exist_ok=True)
    public = directory/'observation.json'
    write_json(public, harness.observe())
    deadline = time.monotonic()+timeout_s
    while not harness.terminated and not harness.failed:
        if time.monotonic() > deadline:
            harness.backend.hold()
            write_json(directory/'session-result.json', {'state': 'wall_timeout', 'task_success_claimed': False})
            raise TimeoutError('Agent mailbox wall-time budget exhausted')
        pending = sorted(p for p in inbox.glob('*.json') if not (replies/p.name).exists())
        if not pending:
            time.sleep(poll_s)
            continue
        for path in pending:
            data = path.read_bytes()
            fingerprint = hashlib.sha256(data).hexdigest()
            try:
                request = json.loads(data)
                expected = {'observation_version', 'observation_token', 'action_id', 'actions'}
                if set(request) != expected or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', request.get('action_id', '')) or path.stem != request['action_id']:
                    raise ValueError('Request fields or action ID/filename mismatch')
                result = harness.execute(**request)
                write_json(replies/path.name, {'ok': True, 'request_sha256': fingerprint, 'result': result})
                if harness.terminated or harness.failed:
                    break
                write_json(public, harness.observe())
            except (ValueError, TypeError) as error:
                write_json(replies/path.name, {'ok': False, 'request_sha256': fingerprint, 'error': str(error)})
    if score_callback:
        score = score_callback()
        write_json(directory/'score-private.json', score)
    answer = {'state': 'backend_failed' if harness.failed else 'terminated',
              'termination': 'model_declaration', 'task_success_claimed_by_harness': False}
    write_json(directory/'session-result.json', answer)
    return answer
