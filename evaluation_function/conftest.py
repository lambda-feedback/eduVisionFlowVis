import pytest


@pytest.fixture(autouse=True)
def separate_instance_dir(tmp_path, monkeypatch):
    # Every call writes to the instance's call log (instance_info.py). Give each
    # test its own folder, so tests don't see each other's calls or fill the
    # real temporary folder.
    monkeypatch.setenv("EDUVISION_INSTANCE_DIR", str(tmp_path))
