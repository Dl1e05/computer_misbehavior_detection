#!/bin/sh
# Creates the private clips bucket and the app's login, limited to it
# (SRS §13.6). Safe to run again: compose runs it on every start.
set -eu

# Waits for MinIO to start: setting the alias already connects.
until mc alias set local "http://clip-storage:9000" \
    "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null 2>&1; do
  sleep 1
done

mc mb --ignore-existing local/clips
# No anonymous read or listing, ever.
mc anonymous set none local/clips
mc admin policy create local be-clips /setup/clips-policy.json
mc admin user add local "$APP_ACCESS_KEY" "$APP_SECRET_KEY"
mc admin policy attach local be-clips --user "$APP_ACCESS_KEY" >/dev/null
echo "clip storage ready"
