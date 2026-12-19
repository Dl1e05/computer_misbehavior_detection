#!/bin/sh
# Restores a backup of stand/backup.sh into the stand's clean database and
# runs the restore drill's check (SRS §18.5, BE-NFR-11). From backend/:
#
#   docker compose down -v          # or a new host: the database must be empty
#   docker compose build
#   stand/restore.sh backups/cmd-<time>.dump
#   docker compose up -d --wait     # migrates it if the backup is older
#
# Starts only the database (its first start creates the app's login), so
# nothing writes meanwhile. Refuses a database that holds any table.
# Restores in one transaction, stopping at the first error, as the schema
# owner of this instance, whose login may have another name than the old
# one's (stand/restore-db.sh). Then app.ops.restore_check compares it with
# the backup's counts file.
set -eu

fail() { echo "restore: $*" >&2; exit 1; }

[ $# -eq 1 ] || fail "usage: stand/restore.sh backups/cmd-<time>.dump"
dump=$1
case $dump in *.dump) ;; *) fail "$dump is not a .dump file of stand/backup.sh" ;; esac
counts=${dump%.dump}.counts
[ -f "$dump" ] && [ -r "$dump" ] || fail "cannot read $dump"
[ -f "$counts" ] && [ -r "$counts" ] || fail "cannot read $counts (written next to each dump)"
[ -f compose.yaml ] || fail "run it from backend/, where compose.yaml is"

# Asked on its own first: in a pipe its failure would go unseen.
running=$(docker compose ps --status running --services)
others=$(echo "$running" | grep -vx database || true)
[ -z "$others" ] || fail "stop the stand first (docker compose stop); running: $(echo "$others" | tr '\n' ' ')"

docker compose up -d --wait database
tables=$(docker compose exec -T database sh -c \
    'psql -At -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT count(*) FROM pg_tables WHERE schemaname = '"'public'"'"')
[ "$tables" = 0 ] || fail "the database is not empty ($tables tables): restore only into a clean one (docker compose down -v)"

echo "restore: restoring $dump"
# The dump and the restore steps into the container (stand/restore-db.sh),
# removed again whatever happens.
inside=/tmp/cmd-restore
trap 'docker compose exec -T database rm -rf "$inside" >/dev/null 2>&1 || true' EXIT
# (A run stopped halfway may have left the folder.)
docker compose exec -T database sh -c 'rm -rf "$1" && mkdir -m 700 "$1"' sh "$inside"
docker compose cp "$dump" "database:$inside/backup.dump"
docker compose cp stand/restore-db.sh "database:$inside/restore-db.sh"
docker compose exec -T database sh "$inside/restore-db.sh" "$inside/backup.dump"

echo "restore: checking it against $counts"
if docker compose run --rm --no-deps -T migrate python -m app.ops.restore_check <"$counts"; then
    echo "restore: done; start the stand: docker compose up -d --wait"
else
    fail "the check failed: do not start the stand on this data"
fi
