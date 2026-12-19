#!/bin/sh
# Makes the stand broker's TLS certificate (port 8883), signed by a small CA
# of its own. Run once per stand, and again to renew (825 days):
#
#   stand/mqtt-certs.sh <host name or IP the ML module connects to>
#
# Writes stand/certs/mqtt/: ca.crt (give it to the ML team), server.crt,
# server.key. The CA's key is deleted at the end: a new certificate means a
# new CA too, so the ML team needs the new ca.crt. Everything is made in a
# temporary folder first: if a step fails, the old files stay as they were.
# Keys never go into git (.gitignore).
set -eu

if [ $# -ne 1 ]; then
    echo "usage: $0 <host name or IP>" >&2
    exit 1
fi
host=$1
case $host in
    *:*) san="IP:$host" ;;          # IPv6
    *[!0-9.]*) san="DNS:$host" ;;   # a name
    *) san="IP:$host" ;;            # IPv4
esac

dir=$(dirname "$0")/certs/mqtt
mkdir -p "$dir"
work=$(mktemp -d "$dir/.new.XXXXXX")
trap 'rm -rf "$work"' EXIT
umask 077

# Every extension is written out, none left to the local openssl.cnf:
# strict clients (Python 3.13's default, so paho on it) refuse a
# certificate without its key identifiers or key usage.
cat > "$work/ca.cnf" <<END
[req]
prompt = no
distinguished_name = name
x509_extensions = ca
[name]
CN = Stand MQTT CA
[ca]
basicConstraints = critical,CA:TRUE
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
END
cat > "$work/server.cnf" <<END
[req]
prompt = no
distinguished_name = name
[name]
CN = $host
END
cat > "$work/server.ext" <<END
subjectAltName = $san
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always
END

# openssl's progress shown only if a step fails. Not -quiet: OpenSSL before
# 3.2 (Ubuntu 22.04, 24.04) does not know it.
quietly() {
    if ! "$@" 2>"$work/openssl.log"; then
        cat "$work/openssl.log" >&2
        exit 1
    fi
}
quietly openssl req -x509 -newkey rsa:3072 -nodes -days 825 -sha256 \
    -config "$work/ca.cnf" -keyout "$work/ca.key" -out "$work/ca.crt"
quietly openssl req -newkey rsa:3072 -nodes -sha256 \
    -config "$work/server.cnf" -keyout "$work/server.key" -out "$work/server.csr"
quietly openssl x509 -req -in "$work/server.csr" -CA "$work/ca.crt" \
    -CAkey "$work/ca.key" -CAcreateserial -days 825 -sha256 \
    -extfile "$work/server.ext" -out "$work/server.crt"
chmod 644 "$work/ca.crt" "$work/server.crt"

# The old key may belong to the broker (uid 1883) after the chown below:
# removing it needs only this folder to be ours.
for file in ca.crt server.crt server.key; do
    rm -f "$dir/$file"
    mv "$work/$file" "$dir/$file"
done
echo "made $dir/{ca.crt,server.crt,server.key} for $san"
echo "now: sudo chown 1883:1883 $dir/server.key (the broker reads it as uid 1883)"
echo "then, if the stand runs: docker compose restart mqtt"
