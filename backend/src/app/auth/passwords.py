"""Password hashing: Argon2id, salted and slow on purpose (SRS §14.1)."""

from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError

# Argon2id with pwdlib's recommended settings; each hash has its own salt.
_hasher = PasswordHash.recommended()


# Short passwords are easy to guess, however slow the hash is.
MIN_PASSWORD_LENGTH = 12


def hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"password must have at least {MIN_PASSWORD_LENGTH} characters"
        )
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _hasher.verify(password, password_hash)
    except UnknownHashError:
        # Not a hash pwdlib knows (e.g. a broken row): no login, no crash.
        return False
