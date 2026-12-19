#!/bin/sh
# The stand's database backup (SRS §18.5, D1-D3 of task 23): a logical dump
# of the whole database (Main DB and Face DB are one PostgreSQL database),
# audit entries included, and next to it the row counts the restore drill
# compares (stand/restore.sh, app.ops.restore_check).
#
#   backup.sh once   one backup, then exit (docker compose run --rm db-backup once)
#   backup.sh loop   one now, then every BACKUP_EVERY seconds (the service)
#
# Connects with the PG* variables compose sets. Writes into /backups:
# <name>.dump (pg_dump custom format) and <name>.counts, keeps the newest
# BACKUP_KEEP pairs. A backup holds face vectors and the audit: personal
# data, so owner-only files (README, "Резервные копии").
set -eu
umask 077

DIR=${BACKUP_DIR:-/backups}
EVERY=${BACKUP_EVERY:-86400}
KEEP=${BACKUP_KEEP:-7}
# What the restore drill compares (§18.5), in this order.
TABLES="cameras zones incidents participants persons consents audit_entries"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) backup: $*"; }
fail() { log "$*" >&2; exit 1; }

case $EVERY in '' | *[!0-9]*) fail "BACKUP_EVERY must be whole seconds" ;; esac
case $KEEP in '' | *[!0-9]*) fail "BACKUP_KEEP must be a whole number" ;; esac
[ "$EVERY" -ge 60 ] || fail "BACKUP_EVERY must be at least 60"
[ "$KEEP" -ge 1 ] || fail "BACKUP_KEEP must be at least 1"

# Rows of one table in the dump: its COPY block, one line per row (COPY
# text format escapes newlines inside values).
rows_in() {
    pg_restore --data-only --table="$2" --file=- "$1" | awk '
        /^COPY / { inside = 1; next }
        inside && $0 == "\\." { inside = 0; next }
        inside { n++ }
        END { print n + 0 }'
}

# The migration revision in the dump (alembic_version's one row).
revision_in() {
    pg_restore --data-only --table=alembic_version --file=- "$1" | awk '
        /^COPY / { inside = 1; next }
        inside && $0 == "\\." { exit }
        inside { print; exit }'
}

backup_once() {
    [ -d "$DIR" ] && [ -w "$DIR" ] || fail "$DIR is missing or not writable (README: mkdir -m 700 backups)"
    name="cmd-$(date -u +%Y%m%dT%H%M%SZ)"
    part="$DIR/.$name.partial"
    trap 'rm -f "$part.dump" "$part.counts"' EXIT
    # Stopped (docker compose stop): the half-written files go too.
    trap 'exit 143' TERM INT
    # One snapshot of the whole database; the counts below come from this
    # same file, so they always match it.
    pg_dump --format=custom --file="$part.dump"
    # Readable to the end, or it is no backup.
    pg_restore --list "$part.dump" >/dev/null
    revision=$(revision_in "$part.dump")
    [ -n "$revision" ] || fail "no migration revision in the dump: is the database migrated?"
    {
        echo "revision $revision"
        for table in $TABLES; do
            echo "$table $(rows_in "$part.dump" "$table")"
        done
    } >"$part.counts"
    # The counts first: a .dump file means the pair is complete.
    mv "$part.counts" "$DIR/$name.counts"
    mv "$part.dump" "$DIR/$name.dump"
    trap - EXIT
    log "$name.dump written ($(wc -c <"$DIR/$name.dump") bytes)"
    prune
}

# Only this script's own files; the newest KEEP pairs stay.
prune() {
    ls -1 "$DIR" | grep -E '^cmd-[0-9]{8}T[0-9]{6}Z\.dump$' | sort -r |
        tail -n +"$((KEEP + 1))" | while read -r old; do
            rm -f "$DIR/$old" "$DIR/${old%.dump}.counts"
            log "removed old backup $old"
        done
    # Left by a backup killed halfway (personal data too). A running one
    # writes its files all the time; an hour untouched is none.
    find "$DIR" -maxdepth 1 -type f -name '.cmd-*.partial.*' -mmin +60 | while read -r left; do
        rm -f "$left"
        log "removed unfinished ${left##*/}"
    done
}

case ${1:-} in
once) backup_once ;;
loop)
    # Stopped: at once, not after docker's 10 s. (compose runs it under an
    # init that passes the signal to the whole group: a backup halfway ends
    # too, and removes its files.)
    trap 'exit 0' TERM INT
    while true; do
        # A failed backup is logged and tried again next time; the loop
        # goes on (a database restarting must not stop the backups). A
        # child shell, not a function: after "||" set -e would be off inside.
        sh "$0" once || log "backup failed; next try in ${EVERY}s"
        # In the background: the shell runs a trap only between commands,
        # and "wait" is one a signal ends.
        sleep "$EVERY" &
        wait $!
    done
    ;;
*) fail "usage: backup.sh once|loop" ;;
esac
