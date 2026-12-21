"""Build the stand-alone web report turned on by `html_report`.

The page is one self-contained file: `report_template.html` holds the CSS and
JavaScript, and the photos and detections are embedded as JSON that the script
turns into the report in the browser.
"""
import base64
import io
import json
import os
import time
import uuid

TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_template.html")
DATA_PLACEHOLDER = "__REPORT_DATA__"

REPORT_FOLDER = "eduvision/reports"
REPORT_MIME_TYPE = "text/html; charset=utf-8"

# Photos are embedded at this size: sharp on a full screen, about 0.2 MB each.
PHOTO_MAX_SIDE = 1280
PHOTO_QUALITY = 80


def report_file_name(now=None):
    """Return the report's file name: `eduvision-report-YYYYMMDD-HHMMSS-<8 hex>.html`.

    The date and time are UTC. The random suffix keeps two reports made in
    the same second from overwriting each other.
    """
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
    return f"eduvision-report-{stamp}-{uuid.uuid4().hex[:8]}.html"


def embed_photo(image):
    """Return a small copy of a PIL image as a data: address."""
    small = image.copy()
    small.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=PHOTO_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def build_report_data(photos, is_correct, target, has_target, colors):
    """Return what the page shows, ready for JSON.

    `photos` are the dicts made by `evaluation_function`. The target's name is
    included only once it was found: until then it could give the answer away.
    """
    return {
        "is_correct": is_correct,
        "has_target": has_target,
        "found_target": target if has_target and is_correct else None,
        "photos": [
            {
                "name": photo["name"],
                "src": photo["src"],
                "size": photo["size"],  # of the upright original, which the corners refer to
                "detections": [
                    {
                        "name": d.name,
                        "confidence": round(d.confidence, 4),
                        "corners": [[round(x, 1), round(y, 1)] for x, y in d.corners],
                        "color": "#%02x%02x%02x" % colors[d.name],
                        "note": d.note,
                    }
                    for d in photo["detections"]
                ],
            }
            for photo in photos
        ],
    }


def build_report_html(data):
    """Return the report page with `data` embedded in it."""
    with open(TEMPLATE_PATH, encoding="utf-8") as f:
        template = f.read()

    # The JSON sits inside a <script> element, so `<` must be escaped or a
    # file name such as "</script><script>..." could end the element and run
    # its own code. `>` and `&` are escaped too, for HTML parsers that are
    # stricter than browsers. JSON.parse turns the escapes back into text.
    payload = (
        json.dumps(data, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return template.replace(DATA_PLACEHOLDER, payload, 1)
