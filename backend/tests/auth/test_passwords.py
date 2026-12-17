import pytest

from app.auth import passwords
from app.auth.passwords import MIN_PASSWORD_LENGTH, hash_password, verify_password

PASSWORD = "correct-horse-battery"


def test_right_password_is_accepted() -> None:
    assert verify_password(PASSWORD, hash_password(PASSWORD))


def test_wrong_password_is_refused() -> None:
    assert not verify_password("correct-horse-batterY", hash_password(PASSWORD))


def test_hash_is_argon2id_and_hides_the_password() -> None:
    stored = hash_password(PASSWORD)
    assert stored.startswith("$argon2id$")
    assert PASSWORD not in stored


def test_same_password_gets_a_new_salt_each_time() -> None:
    # Otherwise two users with one password would have the same hash.
    assert hash_password(PASSWORD) != hash_password(PASSWORD)


@pytest.mark.parametrize("stored", ["not-a-real-hash", "", "$argon2id$broken"])
def test_broken_stored_hash_refuses_instead_of_crashing(stored: str) -> None:
    assert not verify_password(PASSWORD, stored)


def test_short_password_is_refused() -> None:
    with pytest.raises(ValueError, match=str(MIN_PASSWORD_LENGTH)):
        hash_password("x" * (MIN_PASSWORD_LENGTH - 1))


def test_password_of_minimum_length_is_accepted() -> None:
    password = "x" * MIN_PASSWORD_LENGTH
    assert verify_password(password, hash_password(password))


def test_length_rule_does_not_lock_out_old_passwords() -> None:
    # Only new passwords are checked: a rule raised later must not stop
    # users with an older, shorter password from logging in.
    stored_before_the_rule = passwords._hasher.hash("short")
    assert verify_password("short", stored_before_the_rule)
