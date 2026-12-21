from typing import Any

from lf_toolkit.preview import Params, Preview, Result


def preview_function(response: Any, params: Params) -> Result:
    """Return an empty preview.

    Responses are uploaded photos, which the platform already shows, so there is
    nothing to preview before the student submits.
    """
    return Result(preview=Preview())
