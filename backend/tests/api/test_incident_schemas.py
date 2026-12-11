"""What the incident API may never send (SRS §8.3, §9.4, §11, §13.6)."""

import pytest
from pydantic import BaseModel

from app.api.v1 import incidents

# Field names that must never appear in any response model.
NEVER = {
    "source_ref",  # camera stream address: can hold a password
    "access_settings",
    "location",  # where the clip file is stored
    "snapshot_ref",  # identification only
    "embedding",
    "embedding_model_version",
    "password_hash",
}

MODELS = [
    value
    for value in vars(incidents).values()
    if isinstance(value, type)
    and issubclass(value, BaseModel)
    and value.__module__ == incidents.__name__
]


def test_models_are_found() -> None:
    # Guards the test itself: an empty list would make it pass vacuously.
    assert {model.__name__ for model in MODELS} >= {
        "IncidentCameraOut",
        "IncidentCard",
        "ParticipantOut",
        "ClipOut",
    }


@pytest.mark.parametrize("model", MODELS, ids=lambda model: model.__name__)
def test_model_sends_nothing_internal(model: type[BaseModel]) -> None:
    assert not set(model.model_fields) & NEVER
