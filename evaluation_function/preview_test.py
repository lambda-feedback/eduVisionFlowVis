from .preview import Params, preview_function


def test_preview_is_empty():
    response = [{"name": "a.jpg", "url": "https://example.com/a.jpg"}]

    assert preview_function(response, Params())["preview"] == {}
