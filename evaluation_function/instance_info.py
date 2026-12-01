"""Where a request ran: which Lambda instance and process, and what ran there before.

The `preview_debug` test and the `debug` output use this to find out when
Lambda Feedback calls `preview`, and whether the evaluation that follows runs
on an instance that a preview has already started, with the model loaded.

On Lambda, /tmp belongs to one instance, is shared by all of its processes and
starts empty, so an ID and a call log kept there describe the instance.
"""
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field

# When this process loaded this module, which comes after the slow imports
# such as torch, so it is not the moment the process started.
LOADED_AT = time.time()

# Only the end of the log is read, so it can't slow down a long-lived instance.
MAX_LOG_LINES = 1000


@dataclass
class CallInfo:
    kind: str
    time: float
    instance: str
    pid: int
    seconds_since_load: float
    # (time, kind, pid) of every earlier call on this instance, oldest first.
    earlier_calls: list = field(default_factory=list)

    def count(self, kind, this_process_only=False):
        return sum(
            1 for _, call_kind, pid in self.earlier_calls
            if call_kind == kind and (not this_process_only or pid == self.pid)
        )

    def seconds_since_last(self, kind):
        times = [call_time for call_time, call_kind, _ in self.earlier_calls if call_kind == kind]
        return self.time - times[-1] if times else None


def _state_dir():
    return os.environ.get("EDUVISION_INSTANCE_DIR") or tempfile.gettempdir()


def instance_id():
    """Return this instance's ID, creating it on the instance's first call."""
    path = os.path.join(_state_dir(), "eduvision-instance-id")
    try:
        with open(path, "x", encoding="utf-8") as f:
            new_id = uuid.uuid4().hex[:8]
            f.write(new_id)
            return new_id
    except FileExistsError:
        with open(path, encoding="utf-8") as f:
            # Empty only if another process is still writing it.
            return f.read().strip() or "unknown"


def _read_calls(path):
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()[-MAX_LOG_LINES:]
    except FileNotFoundError:
        return []
    calls = []
    for line in lines:
        parts = line.split()
        if len(parts) == 3:
            try:
                calls.append((float(parts[0]), parts[1], int(parts[2])))
            except ValueError:
                pass
    return calls


def record_call(kind):
    """Log a `preview` or `eval` call on this instance and describe where it ran.

    Never raises: a problem with /tmp must not affect the preview or evaluation.
    """
    now = time.time()
    pid = os.getpid()
    try:
        instance = instance_id()
        path = os.path.join(_state_dir(), "eduvision-calls.log")
        earlier_calls = _read_calls(path)
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{now:.3f} {kind} {pid}\n")
    except OSError:
        instance, earlier_calls = "unknown", []
    return CallInfo(kind, now, instance, pid, now - LOADED_AT, earlier_calls)


def _plural(count, word):
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def describe_call(info):
    """Describe `info` as short lines of text, without Markdown."""
    process_previews = info.count("preview", this_process_only=True)
    process_evals = info.count("eval", this_process_only=True)
    lines = [
        f"Instance {info.instance}, process {info.pid}, "
        f"code loaded {info.seconds_since_load:.1f} s before this call",
    ]
    if process_previews + process_evals == 0:
        lines.append("This is the first call this process handled")
    else:
        lines.append(
            f"Earlier in this process: {_plural(process_previews, 'preview')}, "
            f"{_plural(process_evals, 'evaluation')}"
        )
    lines.append(
        f"Earlier on this instance: {_plural(info.count('preview'), 'preview')}, "
        f"{_plural(info.count('eval'), 'evaluation')}"
    )
    since_preview = info.seconds_since_last("preview")
    if since_preview is not None:
        lines.append(f"Last preview on this instance: {since_preview:.1f} s before this call")
    return lines
