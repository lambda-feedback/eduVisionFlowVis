"""Make the raw eval and preview requests available to the functions.

lf_toolkit passes `evaluation_function` only `response`, `answer` and `params`,
and `preview_function` only `response` and `params`, and drops every other
field of the request. `capture_requests` wraps the server's handlers so that,
while a request is being handled, `current_request()` returns all of it.
`debug` and `preview_debug` use this to show what the platform actually sends,
for example whether it identifies the user.
"""
import contextvars
import json
import re

# lf_toolkit runs the functions in a worker thread, and anyio copies the
# context into that thread, so the value set by the handler is visible there.
_current_request = contextvars.ContextVar("eduvision_current_request", default=None)

# The only request fields lf_toolkit passes on, per command.
PASSED_FIELDS = {
    "eval": ("response", "answer", "params"),
    "preview": ("response", "params"),
}

MAX_STRING_LENGTH = 500
MAX_LIST_ITEMS = 10
MAX_DEPTH = 8


def capture_requests(server):
    """Wrap `server`'s eval and preview handlers so `current_request()` works in them."""
    # lf_toolkit has no public hook for this, so wrap the handler's methods.
    handler = server._handler
    for command in PASSED_FIELDS:
        _wrap_handler(handler, f"handle_{command}")


def _wrap_handler(handler, method_name):
    handle = getattr(handler, method_name)

    async def capturing_handle(req):
        token = _current_request.set(req.get("params"))
        try:
            return await handle(req)
        finally:
            _current_request.reset(token)

    setattr(handler, method_name, capturing_handle)


def current_request():
    """Return the raw request being handled, or None outside a served request."""
    return _current_request.get()


def request_fields(request, command="eval"):
    """Return (all field names, the ones lf_toolkit does not pass on), sorted."""
    if not isinstance(request, dict):
        return [], []
    fields = sorted(str(key) for key in request)
    return fields, [name for name in fields if name not in PASSED_FIELDS[command]]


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
        fields, dropped = request_fields(request)
        field_list = ", ".join(f"`{name}`" for name in fields) or "none"
        dropped_list = ", ".join(f"`{name}`" for name in dropped) or "none"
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
