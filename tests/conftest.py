import os

import pytest


@pytest.fixture(autouse=True)
def offline_aws(request, monkeypatch) -> None:
    """Dummy AWS credentials for offline tests, so none can use the developer's own login.

    Live tests (the llm marker) keep the real environment."""
    if request.node.get_closest_marker("llm"):
        return
    for var in [name for name in os.environ if name.startswith("AWS_")]:
        monkeypatch.delenv(var)
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
