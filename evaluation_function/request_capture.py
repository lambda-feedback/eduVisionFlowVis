"""Make the raw eval request available to the evaluation function.

lf_toolkit passes `evaluation_function` only `response`, `answer` and `params`,
and drops every other field of the request. `capture_eval_requests` wraps the
server's eval handler so that, while a request is being evaluated,
`current_request()` returns all of it. `debug` uses this to show what the
platform actually sends, for example whether it identifies the user.
"""
import contextvars
import json
import re

# lf_toolkit runs the evaluation function in a worker thread, and anyio copies
# the context into that thread, so the value set by the handler is visible there.
_current_request = contextvars.ContextVar("eduvision_current_request", default=None)

# The only request fields lf_toolkit passes to the evaluation function.
PASSED_FIELDS = ("response", "answer", "params")

MAX_STRING_LENGTH = 500
MAX_LIST_ITEMS = 10
MAX_DEPTH = 8


def capture_eval_requests(server):
    """Wrap `server`'s eval handler so `current_request()` works during evaluation."""
    # lf_toolkit has no public hook for this, so wrap the handler's method.
    handler = server._handler
    handle_eval = handler.handle_eval

    async def capturing_handle_eval(req):
        token = _current_request.set(req.get("params"))
        try:
            return await handle_eval(req)
        finally:
            _current_request.reset(token)

    handler.handle_eval = capturing_handle_eval


def current_request():
    """Return the raw request being evaluated, or None outside a served request."""
    return _current_request.get()


def _shorten(value, depth=0):
    if depth > MAX_DEPTH:
        return "..."
    if isinstance(value, dict):
        return {str(key): _shorten(item, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        items = [_shorten(item, depth + 1) for item in value[:MAX_LIST_ITEMS]]
        if len(value) > MAX_LIST_ITEMS:
            items.append(f"... {len(value) - MAX_LIST_ITEMS} more items")
        return items
    if isinstance(value, str) and len(value) > MAX_STRING_LENGTH:
        return f"{value[:MAX_STRING_LENGTH]}... ({len(value)} characters)"
    return value


def request_debug_markdown(request):
    """Describe `request` in Markdown: its fields, then the request itself as JSON."""
    if request is None:
        return "*Not available: the function was not called through the server.*"

    if isinstance(request, dict):
        fields = sorted(str(key) for key in request)
        dropped = [field for field in fields if field not in PASSED_FIELDS]
        field_list = ", ".join(f"`{field}`" for field in fields) or "none"
        dropped_list = ", ".join(f"`{field}`" for field in dropped) or "none"
    else:
        field_list = f"not an object ({type(request).__name__})"
        dropped_list = "none"

    body = json.dumps(_shorten(request), indent=2, ensure_ascii=False, default=repr)
    # Use a fence longer than any run of backticks in the body, so the body
    # can't end the code block early.
    longest_run = max((len(run) for run in re.findall(r"`+", body)), default=0)
    fence = "`" * max(3, longest_run + 1)

    return (
        f"- **Fields sent:** {field_list}\n"
        f"- **Not passed to the function by lf_toolkit:** {dropped_list}\n\n"
        f"{fence}json\n{body}\n{fence}"
    )
