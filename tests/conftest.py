from pathlib import Path

import pytest

from support.assistant import Assistant
from support.config import Settings
from support.handoff import HandoffQueue

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def settings():
    return Settings(docs_dir=str(ROOT / "sample-docs"), db_path=":memory:")


@pytest.fixture
def assistant(settings):
    return Assistant(settings, HandoffQueue(":memory:"))


class FakeLLM:
    """Stands in for the model: returns whatever dict the test sets up."""

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def complete_json(self, system, user):
        self.calls.append(user)
        if self.error:
            raise self.error
        return self.response


@pytest.fixture
def make_assistant(settings):
    def factory(llm):
        return Assistant(settings, HandoffQueue(":memory:"), llm=llm)

    return factory
