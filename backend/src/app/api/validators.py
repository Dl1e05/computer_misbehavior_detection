"""Checks shared by request bodies, applied by pydantic (a 400 if they fail)."""

from typing import Annotated

from pydantic import AfterValidator


def storable(value: str) -> str:
    # Postgres text cannot hold U+0000: saving it would fail with a 500 and
    # no audit entry, so it is refused here as a bad request.
    if "\x00" in value:
        raise ValueError("text must not contain U+0000")
    return value


def trimmed(value: str) -> str:
    # " Lobby " would show padded, "   " as an empty label to every user.
    value = value.strip()
    if not value:
        raise ValueError("must not be blank")
    return value


# Text that can be saved as it is.
StorableStr = Annotated[str, AfterValidator(storable)]
