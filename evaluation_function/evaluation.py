"""Evaluate a response: find the objects in the student's photos and mark it.

The steps live in their own modules: `detection.py` finds the objects,
`drawing.py` draws them on the photo, `report.py` builds the web report. This
file reads the question's parameters, decides the mark and writes the feedback.
"""
import time
from typing import Any, NamedTuple, Optional

from lf_toolkit.evaluation import Params, Result
from lf_toolkit.evaluation.image_upload import upload_image

from . import colour_rules
from .detection import DEFAULT_CONF_THRESHOLD, DEFAULT_MODEL_NAME, detect, find_model, load_model, load_photo
from .drawing import class_colors, draw_detections
from .file_upload import upload_file
from .report import REPORT_FOLDER, REPORT_MIME_TYPE, build_report_data, build_report_html, embed_photo, report_file_name

IMAGE_FOLDER = "eduvision"


class Settings(NamedTuple):
    """The question's parameters, checked against the model."""

    model_name: str
    conf_threshold: float
    colour_rules: bool
    target: Optional[str]  # the target's class name; None if not set or not in the model
    class_indices: Optional[list]  # None means every class
    warnings: list


def read_settings(params):
    """Return (`Settings`, model). Wrong parameters become warnings, not errors."""
    warnings = []

    requested_model = params.get("model_name", DEFAULT_MODEL_NAME)
    model_name = find_model(requested_model)
    if model_name is None:
        warnings.append(
            f"Model `{requested_model}` does not exist, so the default model `{DEFAULT_MODEL_NAME}` was used."
        )
        model_name = DEFAULT_MODEL_NAME
    model = load_model(model_name)

    # Names are matched ignoring case and surrounding spaces.
    index_of = {_plain(name): index for index, name in model.names.items()}

    allowed_classes = params.get("allowed_classes", None)
    if allowed_classes and not isinstance(allowed_classes, list):
        allowed_classes = [allowed_classes]
    class_indices = None
    if allowed_classes:
        for name in allowed_classes:
            if _plain(name) not in index_of:
                warnings.append(
                    f"Class `{name}` in `allowed_classes` does not exist in model `{model_name}` and was ignored."
                )
        # An empty list would mean "no class" to YOLO, so it becomes "every class".
        class_indices = [index_of[_plain(name)] for name in allowed_classes if _plain(name) in index_of] or None
        if class_indices is None:
            warnings.append("No class in `allowed_classes` is valid, so all classes were detected.")

    target = None
    requested_target = params.get("target", None)
    if requested_target:
        target_index = index_of.get(_plain(requested_target))
        if target_index is None:
            warnings.append(
                f"Target class `{requested_target}` does not exist in model `{model_name}`, "
                "so the response cannot be marked correct."
            )
        else:
            target = model.names[target_index]
            # `allowed_classes` must not make the target impossible to find.
            if class_indices is not None and target_index not in class_indices:
                class_indices.append(target_index)

    settings = Settings(
        model_name=model_name,
        conf_threshold=params.get("conf_threshold", DEFAULT_CONF_THRESHOLD),
        # The checks only make sense for a model with the FlowVis classes.
        colour_rules=bool(params.get("colour_rules", True)) and colour_rules.applies_to(model.names.values()),
        target=target,
        class_indices=class_indices,
        warnings=warnings,
    )
    return settings, model


def _plain(name):
    return str(name).strip().casefold()


class Timer:
    """Adds up how long each step took over all photos."""

    def __init__(self):
        self.start = time.time()
        self.seconds = {}

    def run(self, step, function, *args):
        start = time.time()
        try:
            return function(*args)
        finally:
            self.seconds[step] = self.seconds.get(step, 0.0) + time.time() - start

    def total(self):
        return time.time() - self.start


def _block(text):
    # lf_toolkit joins the feedback items and shows only their text, with items
    # of the same name grouped together, so every name is used once. The blank
    # lines around it keep Markdown headings and lists working after the join.
    return f"\n\n{text.strip()}\n\n"


def _describe_photo(number, name, photo):
    """The photo's heading and what was found in it, one line per kind of part.

    The same part found more than once shares a line, the surest kinds first.
    """
    heading = f"### Photo {number}: {name}"
    if photo["load_error"]:
        return f"{heading}\n\n*Could not load image: {photo['load_error']}*"
    if not photo["detections"]:
        return f"{heading}\n\n*No parts found.*"

    groups = {}
    for d in sorted(photo["detections"], key=lambda d: -d.confidence):
        groups.setdefault(d.name, []).append(d)
    lines = []
    for part, found in groups.items():
        count = f" \u00d7{len(found)}" if len(found) > 1 else ""
        confidences = ", ".join(f"{d.confidence:.0%}" for d in found)
        notes = "; ".join(d.note for d in found if d.note)
        lines.append(f"- **{part}**{count}: {confidences}" + (f" *({notes})*" if notes else ""))
    total = len(photo["detections"])
    return f"{heading}\n\n**{total} part{'s' if total != 1 else ''} found**\n\n" + "\n".join(lines)


def _describe_summary(photos):
    found = sum(len(photo["detections"]) for photo in photos)
    return (
        f"### Results\n\nFound **{found} part{'s' if found != 1 else ''}** in "
        f"**{len(photos)} photo{'s' if len(photos) != 1 else ''}**. "
        "Each part has a box on the photo with its name and how sure the model is."
    )


def _describe_debug(settings, model, timer):
    classes = "all" if settings.class_indices is None else ", ".join(model.names[i] for i in settings.class_indices)
    rows = "\n".join(f"| {step} | {seconds:.3f} |" for step, seconds in timer.seconds.items())
    return (
        "### Debug\n\n"
        f"- **Model:** `{settings.model_name}`\n"
        f"- **Confidence threshold:** `{settings.conf_threshold}`\n"
        f"- **Colour checks:** `{'on' if settings.colour_rules else 'off'}`\n"
        f"- **Classes searched:** {classes}\n"
        f"- **Target:** {settings.target or 'none'}\n\n"
        f"| Step, all photos together | Time (s) |\n|---|---|\n{rows}\n| **Total** | **{timer.total():.3f}** |"
    )


def evaluation_function(response: Any, answer: Any, params: Params) -> Result:
    if not response:
        return Result(
            is_correct=False,
            feedback_items=[(
                "no-image",
                _block("### No Image Provided\n\nPlease upload at least one image to be evaluated."),
            )],
        )

    timer = Timer()
    debug = params.get("debug", False)
    draw_images = params.get("draw_images", True)
    html_report = params.get("html_report", False)
    settings, model = timer.run("Model", read_settings, params)
    colors = class_colors(model.names.values())

    def error_detail(error):
        # Storage errors can name buckets and accounts, so only `debug` shows them.
        return f": {error}" if debug else ""

    photos = []
    photo_items = []
    for index, item in enumerate(response):
        name = item.get("name") or f"image_{index}.jpg"
        photo = {"name": str(name), "size": None, "src": None, "detections": [], "load_error": None}
        photos.append(photo)
        image = None
        try:
            image = timer.run("Load photo", load_photo, item["url"])
        except Exception as e:
            photo["load_error"] = str(e)
        else:
            photo["detections"] = timer.run(
                "Detect", detect, model, image,
                settings.conf_threshold, settings.class_indices, settings.colour_rules,
            )
            photo["size"] = image.size
            if html_report:
                # Only this small copy is kept: a phone photo takes about 40 MB of memory.
                photo["src"] = timer.run("Report photo", embed_photo, image)
        text = _describe_photo(index + 1, name, photo)

        if draw_images and image is not None:
            try:
                annotated = timer.run("Draw", draw_detections, image, photo["detections"], colors)
                url = timer.run("Upload photo", upload_image, annotated, IMAGE_FOLDER)
                text += f"\n\n![{name}]({url})"
            except Exception as e:
                text += f"\n\n*Image upload failed for {name}{error_detail(e)}*"
        photo_items.append((f"photo-{index}", _block(f"{text}\n\n---")))

    # With a target, that class must be found in at least one photo. Without
    # one, any object is enough. A target the model does not know is never found.
    found = {d.name for photo in photos for d in photo["detections"]}
    is_correct = settings.target in found if params.get("target", None) else bool(found)

    feedback_items = []
    if settings.warnings:
        feedback_items.append(
            ("warnings", _block("\n\n".join(f"**Warning:** {warning}" for warning in settings.warnings)))
        )

    if html_report:
        try:
            data = build_report_data(photos, is_correct, settings.target, bool(params.get("target", None)), colors)
            page = build_report_html(data).encode("utf-8")
            url = timer.run("Upload report", upload_file, page, report_file_name(), REPORT_MIME_TYPE, REPORT_FOLDER)
            text = f"### Interactive report\n\n[Open the interactive report]({url}) to see every part on your photos."
        except Exception as e:
            text = f"*Interactive report upload failed{error_detail(e)}*"
        feedback_items.append(("report", _block(text)))

    feedback_items.append(("summary", _block(_describe_summary(photos))))
    feedback_items += photo_items

    if params.get("debug_response", False):
        feedback_items.append(("debug-response", _block(f"**Response Structure:** {response!r}")))
    if debug:
        feedback_items.append(("debug", _block(_describe_debug(settings, model, timer))))

    return Result(is_correct=is_correct, feedback_items=feedback_items)
