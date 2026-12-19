"""The broker's TLS certificate is one a strict client accepts (stand/mqtt-certs.sh).

ML connects with paho on Python, whose default TLS context verifies
strictly since 3.13 (VERIFY_X509_STRICT): a certificate without key
identifiers or key usage is refused, though openssl's own check passes it.
"""

import shutil
import socket
import ssl
import stat
import subprocess
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "stand" / "mqtt-certs.sh"


def make(tmp_path: Path, host: str) -> Path:
    """Runs the script in a copy of its folder; the certificates' folder."""
    stand = tmp_path / "stand"
    stand.mkdir()
    shutil.copy(SCRIPT, stand)
    sh = shutil.which("sh")
    assert sh
    subprocess.run(  # noqa: S603 - our own script, fixed arguments
        [sh, str(stand / "mqtt-certs.sh"), host], check=True, capture_output=True
    )
    return stand / "certs" / "mqtt"


def handshake(certs: Path, name: str) -> str:
    """A TLS handshake as ML makes it: Python's default context, our CA."""
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(certs / "server.crt", certs / "server.key")
    errors: list[Exception] = []
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def answer() -> None:
            connection, _ = listener.accept()
            try:
                with server.wrap_socket(connection, server_side=True):
                    pass
            except (ssl.SSLError, OSError) as error:
                errors.append(error)

        thread = threading.Thread(target=answer)
        thread.start()
        client = ssl.create_default_context(cafile=certs / "ca.crt")
        # What made the difference: the default, not something set here.
        assert client.verify_flags & ssl.VERIFY_X509_STRICT
        try:
            with (
                socket.create_connection(listener.getsockname(), timeout=5) as raw,
                client.wrap_socket(raw, server_hostname=name) as tls,
            ):
                version = tls.version() or ""
        finally:
            thread.join(timeout=5)
    return version


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_a_strict_client_accepts_the_broker(tmp_path: Path, host: str) -> None:
    certs = make(tmp_path, host)
    assert handshake(certs, host).startswith("TLSv1.")


def test_a_strict_client_refuses_another_name(tmp_path: Path) -> None:
    certs = make(tmp_path, "stand.example")
    with pytest.raises(ssl.SSLCertVerificationError, match="mismatch"):
        handshake(certs, "localhost")


def test_only_what_is_needed_is_kept(tmp_path: Path) -> None:
    certs = make(tmp_path, "127.0.0.1")
    # The CA key is gone: nobody can sign another certificate with it.
    assert sorted(path.name for path in certs.iterdir()) == [
        "ca.crt",
        "server.crt",
        "server.key",
    ]
    assert stat.S_IMODE((certs / "server.key").stat().st_mode) == 0o600
    assert stat.S_IMODE((certs / "ca.crt").stat().st_mode) == 0o644


def extensions(certificate: Path) -> str:
    openssl = shutil.which("openssl")
    assert openssl
    names = "basicConstraints,keyUsage,extendedKeyUsage,subjectKeyIdentifier,"
    names += "authorityKeyIdentifier,subjectAltName"
    shown = subprocess.run(  # noqa: S603 - fixed arguments
        [openssl, "x509", "-in", str(certificate), "-noout", "-ext", names],
        check=True,
        capture_output=True,
        text=True,
    )
    return shown.stdout


def test_the_certificates_say_what_they_are_for(tmp_path: Path) -> None:
    # RFC 5280: what each one may be used for, and which key signed it.
    certs = make(tmp_path, "127.0.0.1")
    ca = extensions(certs / "ca.crt")
    for line in ("CA:TRUE", "Certificate Sign, CRL Sign", "Subject Key Identifier"):
        assert line in ca
    server = extensions(certs / "server.crt")
    for line in (
        "CA:FALSE",
        "Digital Signature, Key Encipherment",
        "TLS Web Server Authentication",
        "Subject Key Identifier",
        "Authority Key Identifier",
        "IP Address:127.0.0.1",
    ):
        assert line in server
