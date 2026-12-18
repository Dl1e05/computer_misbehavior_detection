#!/bin/sh
# Makes the stand broker's TLS certificate (port 8883), signed by a small CA
# of its own. Run once per stand:
#
#   stand/mqtt-certs.sh <host name or IP the ML module connects to>
#
# Writes stand/certs/mqtt/: ca.crt (give it to the ML team), server.crt,
# server.key. The CA's key is deleted at the end: a new certificate means
# running this again. Keys never go into git (.gitignore).
set -eu

if [ $# -ne 1 ]; then
    echo "usage: $0 <host name or IP>" >&2
    exit 1
fi
host=$1
case $host in
    *[!0-9.]*) san="DNS:$host" ;;
    *) san="IP:$host" ;;
esac

dir=$(dirname "$0")/certs/mqtt
mkdir -p "$dir"
cd "$dir"
umask 077

openssl req -x509 -newkey rsa:3072 -nodes -days 825 -sha256 \
    -subj "/CN=Stand MQTT CA" -keyout ca.key -out ca.crt 2>/dev/null
openssl req -newkey rsa:3072 -nodes -sha256 \
    -subj "/CN=$host" -keyout server.key -out server.csr 2>/dev/null
printf 'subjectAltName=%s\nextendedKeyUsage=serverAuth\n' "$san" > server.ext
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
    -days 825 -sha256 -extfile server.ext -out server.crt 2>/dev/null
rm -f ca.key ca.srl server.csr server.ext
chmod 644 ca.crt server.crt
echo "made $dir/{ca.crt,server.crt,server.key} for $san"
echo "now: sudo chown 1883:1883 $dir/server.key (the broker reads it as uid 1883)"
