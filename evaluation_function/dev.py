"""Try the function on your own photos: python -m evaluation_function.dev <photo> [<photo> ...]"""
import sys
from pathlib import Path

from lf_toolkit.evaluation import Params

from .evaluation import evaluation_function


def dev():
    photos = [Path(argument).resolve() for argument in sys.argv[1:]]
    if not photos:
        print(__doc__)
        return

    response = [{"name": photo.name, "url": f"file://{photo}"} for photo in photos]
    # Drawing is off because it needs the cloud storage for the annotated photos.
    result = evaluation_function(response, None, Params(draw_images=False)).to_dict()

    print("Correct:", result["is_correct"])
    print(result["feedback"])


if __name__ == "__main__":
    dev()
