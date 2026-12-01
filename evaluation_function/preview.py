from datetime import datetime, timezone
from typing import Any
from lf_toolkit.preview import Result, Params, Preview

from .instance_info import describe_call, record_call
from .request_capture import current_request, request_fields


def preview_function(response: Any, params: Params) -> Result:
    """
    Function used to preview a student response.
    ---
    The handler function passes two arguments to preview_function():

    - `response` which is the answer provided by the student.
    - `params` which are any extra parameters that may be useful.

    This evaluation function only accepts image upload responses (a list
    of `{url, name, ...}` objects), which have no symbolic representation
    to preview server-side. The platform already shows the uploaded image
    itself, so this returns an empty preview instead of attempting to
    parse the response as a math expression (which would just surface a
    raw parser error to the student).

    With the `preview_debug` parameter, the preview instead reports when and
    where it ran, to test whether and when the platform calls it for image
    uploads, and which of its fields the platform shows.
    """

    # Logged even without `preview_debug`, so an evaluation's `debug` output
    # can tell whether a preview ran on the same instance before it.
    call = record_call("preview")

    if not params.get("preview_debug", False):
        return Result(preview=Preview())

    try:
        return Result(preview=_debug_preview(call, response))
    except Exception as e:
        # The student sees the preview while still answering, so it must never fail.
        return Result(preview=Preview(feedback=f"preview_debug failed: {type(e).__name__}"))


def _describe_response(response):
    if isinstance(response, list):
        names = [
            str(item.get("name", "?")) if isinstance(item, dict) else type(item).__name__
            for item in response
        ]
        return f"{len(response)} item(s): {', '.join(names) or 'none'}"
    text = repr(response)
    return f"{type(response).__name__}: {text[:80]}{'...' if len(text) > 80 else ''}"


def _debug_preview(call, response):
    # Each field carries its own marker, so whichever the platform shows names itself.
    number = call.count("preview") + 1
    called_at = datetime.fromtimestamp(call.time, timezone.utc).strftime("%H:%M:%S UTC")
    fields, dropped = request_fields(current_request(), "preview")
    request_line = f"Request fields: {', '.join(fields) or 'not available'}"
    if dropped:
        request_line += f" (not passed to preview_function: {', '.join(dropped)})"

    lines = [
        f"preview_debug: this is the feedback field, preview call {number} on this instance",
        f"Called at {called_at}",
        *describe_call(call),
        f"Response: {_describe_response(response)}",
        request_line,
    ]
    return Preview(
        latex=rf"\text{{preview\_debug: latex field, preview call {number}}}",
        sympy=f"preview_debug: sympy field, preview call {number}",
        # Two spaces before a newline keep the line break if this is read as Markdown.
        feedback="  \n".join(lines),
    )
