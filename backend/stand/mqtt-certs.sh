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

# -quiet: only errors are printed.
openssl req -quiet -x509 -newkey rsa:3072 -nodes -days 825 -sha256 \
    -subj "/CN=Stand MQTT CA" -keyout "$work/ca.key" -out "$work/ca.crt"
openssl req -quiet -newkey rsa:3072 -nodes -sha256 \
    -subj "/CN=$host" -keyout "$work/server.key" -out "$work/server.csr"
printf 'subjectAltName=%s\nextendedKeyUsage=serverAuth\n' "$san" > "$work/server.ext"
openssl x509 -req -in "$work/server.csr" -CA "$work/ca.crt" \
    -CAkey "$work/ca.key" -CAcreateserial -days 825 -sha256 \
    -extfile "$work/server.ext" -out "$work/server.crt" 2>/dev/null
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
