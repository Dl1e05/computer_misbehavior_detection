#!/bin/sh
# Runs inside the database container (stand/restore.sh copies it in, the
# restore drill's tests run it the same way): restores a dump of
# stand/backup.sh into this instance's empty database, as its schema owner
# (POSTGRES_USER), whatever the old one was called.
#
# The dump's tables and data take --no-owner. Its default privileges
# (migration dc79901129d9: tables and sequences the owner creates later
# reach app_runtime) name the old owner, which --no-owner keeps; they are
# rewritten for this owner. They come last, as pg_dump orders them: set
# before the tables, they would add to the tables' own rights (UPDATE on
# the audit). All in one transaction, stopping at the first error.
set -eu

fail() { echo "restore-db: $*" >&2; exit 1; }

[ $# -eq 1 ] || fail "usage: restore-db.sh <dump>"
dump=$1
[ -r "$dump" ] || fail "cannot read $dump"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

pg_restore --list "$dump" >"$work/all.list"
grep ' DEFAULT ACL ' "$work/all.list" >"$work/defaults.list" || true
grep -v ' DEFAULT ACL ' "$work/all.list" >"$work/rest.list"

# The default privileges, for this owner. The stand's dumps hold only the
# old owner's; those of several roles cannot all be this owner's.
pg_restore --use-list="$work/defaults.list" --file="$work/defaults.sql" "$dump"
role='^ALTER DEFAULT PRIVILEGES FOR ROLE ("[^"]+"|[^ ]+) '
roles=$(sed -nE "s/$role.*/\1/p" "$work/defaults.sql" | sort -u | wc -l)
[ "$roles" -le 1 ] || fail "default privileges of $roles roles in the dump: only the old owner's can move over"

# Everything else first, written out whole (a failed pg_restore stops here,
# before anything reaches the database), then the defaults.
pg_restore --no-owner --use-list="$work/rest.list" --file="$work/restore.sql" "$dump"
sed -E "s/$role/ALTER DEFAULT PRIVILEGES FOR ROLE CURRENT_USER /" \
    "$work/defaults.sql" >>"$work/restore.sql"
# (Query results to nowhere: the dump's set_config and setval echo theirs.)
psql -X -q -v ON_ERROR_STOP=1 --single-transaction --output=/dev/null \
    -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f "$work/restore.sql"
