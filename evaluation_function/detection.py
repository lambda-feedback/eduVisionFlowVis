"""Load a model and a photo, and find the objects in the photo."""
import io
import os
from typing import NamedTuple, Optional

import numpy as np
import requests
from PIL import Image, ImageOps
from ultralytics import YOLO

from . import colour_rules

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_NAME = "best.pt"
# Chosen on indoor test photos: from 0.5 to 0.7 false detections drop from 10 to 4 and
# correct parts from 480 to 473 of 494; above 0.7 many more parts are lost.
DEFAULT_CONF_THRESHOLD = 0.7

DOWNLOAD_TIMEOUT = 30  # seconds

_model_cache = {}


class Detection(NamedTuple):
    corners: list  # the box's 4 (x, y) points in photo pixels
    confidence: float
    name: str
    note: Optional[str] = None  # what a colour check changed, if anything


def find_model(model_name):
    """Return `model_name` as a file in this folder, or None if there is no such model.

    Folders are stripped, so a question cannot load a file from anywhere else.
    """
    name = os.path.basename(str(model_name))
    if name.endswith(".pt") and os.path.isfile(os.path.join(MODEL_DIR, name)):
        return name
    return None


def load_model(model_name=DEFAULT_MODEL_NAME):
    if model_name not in _model_cache:
        _model_cache[model_name] = YOLO(os.path.join(MODEL_DIR, model_name))
    return _model_cache[model_name]


# Load the default model at import time so it overlaps the Lambda cold start
# instead of counting against the first request's timeout.
load_model()


def load_photo(url):
    """Open a photo from an http(s) or file:// address, upright and in RGB.

    Phone photos are often stored sideways with an EXIF orientation tag. They are
    rotated here so the model and the drawn boxes use the same pixels.
    """
    if url.startswith("file://"):
        with open(url[len("file://"):], "rb") as f:
            data = f.read()
    else:
        response = requests.get(url, timeout=DOWNLOAD_TIMEOUT)
        response.raise_for_status()  # a clear "404 Not Found" instead of "cannot identify image"
        data = response.content
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def _read_boxes(results, names):
    """Turn YOLO results into (corners, confidence, class name) tuples."""
    found = []
    for res in results:
        # OBB models (the default best.pt) fill `res.obb` with rotated boxes and
        # leave `res.boxes` empty; ordinary models fill `res.boxes`.
        if res.obb is not None:
            boxes, corners = res.obb, res.obb.xyxyxyxy.tolist()
        elif res.boxes is not None:
            boxes = res.boxes
            corners = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for x1, y1, x2, y2 in boxes.xyxy.tolist()]
        else:
            continue
        for points, conf, class_index in zip(corners, boxes.conf.tolist(), boxes.cls.tolist()):
            found.append((points, float(conf), names[int(class_index)]))
    return found


def detect(model, photo, conf_threshold, class_indices=None, use_colour_rules=False):
    """Return the `Detection`s in `photo`, most confident first.

    `class_indices` limits the search to those classes; None means all of them.
    """
    # The colour checks can keep a weak Needle, so look a bit lower first.
    predict_conf = min(conf_threshold, colour_rules.NEEDLE_MIN_CONF) if use_colour_rules else conf_threshold
    found = _read_boxes(model.predict(photo, conf=predict_conf, classes=class_indices), model.names)

    notes = {}
    if use_colour_rules:
        found, changed = colour_rules.apply(np.asarray(photo), found, conf_threshold)
        notes = dict(changed)

    detections = [Detection(*item, note=notes.get(i)) for i, item in enumerate(found)]
    if class_indices is not None:
        # A part renamed by a check must still be one of the allowed classes.
        allowed = {model.names[i] for i in class_indices}
        detections = [d for d in detections if d.name in allowed]
    return sorted(detections, key=lambda d: d.confidence, reverse=True)
