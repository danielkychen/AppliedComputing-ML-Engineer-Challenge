#!/usr/bin/env bash
# Dumps of the catalog database: scheduled, on demand, and restore checks.
#
#   backup.sh schedule   dump whenever the newest dump is an interval old
#   backup.sh now        write one dump, then delete the oldest beyond BACKUP_KEEP
#   backup.sh verify     restore the newest dump into a scratch database
#   backup.sh health     fail when the newest dump is too old
#
# compose/backup.yml runs this in the postgres image. The connection comes
# from libpq's own PG* variables. POSTGRES_PASSWORD_FILE names a file with the
# password (production); without it, libpq reads PGPASSWORD (local stack).
set -euo pipefail
shopt -s inherit_errexit
umask 077

# Fixed on purpose: `verify` drops this database, so its name must never come
# from the environment.
readonly SCRATCH_DB=backup_verify
# Every catalog table. A dump without them is refused, so an emptied database
# can't push the good dumps out of the volume.
readonly EXPECTED_TABLES=(
  alembic_version datasets evaluations files job_runs model_records
  predictions training_runs
)

# What `cleanup` has to remove, whichever way the script ends.
work_dir=
partial=
scratch_in_use=

log() {
  printf '%s backup: %s\n' "$(date -u +%FT%TZ)" "$*" >&2
}

die() {
  log "ERROR: $*"
  exit 1
}

cleanup() {
  local status=$?
  trap - EXIT
  if [[ -n $scratch_in_use ]] && ! drop_scratch; then
    log "ERROR: could not drop the scratch database $SCRATCH_DB"
    status=1
  fi
  # A failed dump must not hold disk space that Postgres may need.
  [[ -z $partial ]] || rm -f -- "$partial"
  [[ -z $work_dir ]] || rm -rf -- "$work_dir"
  exit "$status"
}

# Fails unless the variable $1 is a plain whole number of at least $2.
require_whole_number() {
  local name=$1 minimum=$2 value=${!1:-}
  if ! [[ $value =~ ^[1-9][0-9]{0,7}$ ]] || ((value < minimum)); then
    die "$name must be a whole number of at least $minimum, not '$value'"
  fi
}

check_settings() {
  : "${BACKUP_DIR:?}" "${PGHOST:?}" "${PGUSER:?}" "${PGDATABASE:?}"
  require_whole_number BACKUP_KEEP 1
  require_whole_number BACKUP_INTERVAL_SECONDS 60
}

# Hands libpq the password through a private file, so that it never appears in
# an environment, a command line or a log.
use_password_file() {
  [[ -n ${POSTGRES_PASSWORD_FILE:-} ]] || return 0
  local password
  password=$(<"$POSTGRES_PASSWORD_FILE")
  [[ -n $password ]] || die "$POSTGRES_PASSWORD_FILE is empty"
  password=${password//\\/\\\\}
  password=${password//:/\\:}
  work_dir=$(mktemp -d)
  printf '*:*:*:*:%s\n' "$password" >"$work_dir/pgpass"
  export PGPASSFILE=$work_dir/pgpass
  unset PGPASSWORD
}

# One dump or restore check at a time: a check must not lose the dump that it
# is reading. The lock ends with the process.
take_lock() {
  exec 9>"$BACKUP_DIR/.lock"
  flock 9
}

# Prints finished dumps, oldest first. A dump from the future was written
# before the clock was set back, so it is older than any dump since then.
list_dumps() {
  local now
  now=$(date +%s.%N)
  find "$BACKUP_DIR" -maxdepth 1 -name 'catalog-????????T??????Z.dump' \
    -printf '%T@ %p\n' |
    awk -v now="$now" '{ print ($1 <= now), $0 }' |
    sort -k1,1n -k2,2n |
    cut -d ' ' -f 3-
}

newest_dump() {
  list_dumps | tail -n 1
}

# Prints the age of the newest dump in seconds, or nothing without a dump. The
# age is negative only if every dump is from the future.
newest_dump_age() {
  local dump
  dump=$(newest_dump)
  [[ -z $dump ]] || echo $(($(date +%s) - $(stat -c %Y -- "$dump")))
}

# Fails unless every expected table is in the newline-separated list $1.
require_tables() {
  local table missing=()
  for table in "${EXPECTED_TABLES[@]}"; do
    grep -qxF -- "$table" <<<"$1" || missing+=("$table")
  done
  ((${#missing[@]} == 0)) || die "$2 has no table: ${missing[*]}"
}

# Keeps the new dump and the newest of the others. The new one is left out of
# the sorting, because the clock may have moved back while it was written.
delete_old_dumps() {
  local new_dump=$1 dump
  list_dumps | awk -v new="$new_dump" '$0 != new' | head -n "-$((BACKUP_KEEP - 1))" |
    while IFS= read -r dump; do
      rm -f -- "$dump"
      log "deleted old dump ${dump##*/}"
    done
}

write_dump() {
  local dump contents
  use_password_file
  take_lock
  # A fixed name, so a dump cut short by a crash is overwritten by the next.
  partial=$BACKUP_DIR/.catalog.partial
  # Fail rather than wait for ever behind a migration's table lock.
  pg_dump --format=custom --lock-wait-timeout=60s --file="$partial"
  contents=$(pg_restore --list "$partial")
  require_tables "$(awk '$4 == "TABLE" && $5 == "public" { print $6 }' <<<"$contents")" \
    "the new dump"
  sync -- "$partial"
  dump=$BACKUP_DIR/catalog-$(date -u +%Y%m%dT%H%M%SZ).dump
  mv -- "$partial" "$dump"
  partial=
  log "wrote ${dump##*/} ($(stat -c %s -- "$dump") bytes)"
  delete_old_dumps "$dump"
}

drop_scratch() {
  dropdb --if-exists --force "$SCRATCH_DB"
}

verify_dump() {
  local dump tables
  [[ $PGDATABASE != "$SCRATCH_DB" ]] ||
    die "$SCRATCH_DB is reserved for restore checks but is the live database"
  use_password_file
  take_lock
  dump=$(newest_dump)
  [[ -n $dump ]] || die "there is no dump to verify"
  log "restoring ${dump##*/} into $SCRATCH_DB"
  # Every command below also names the scratch database itself.
  export PGDATABASE=$SCRATCH_DB
  scratch_in_use=1
  drop_scratch
  createdb --template=template0 "$SCRATCH_DB"
  pg_restore --exit-on-error --no-owner --no-acl --dbname="$SCRATCH_DB" "$dump"
  tables=$(psql --no-psqlrc --tuples-only --no-align --dbname="$SCRATCH_DB" \
    --command="SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
  require_tables "$tables" "the restored database"
  log "verified ${dump##*/}: all ${#EXPECTED_TABLES[@]} catalog tables restored"
}

# Prints how long to wait for the next dump: 0 when one is due.
seconds_until_due() {
  local age
  age=$(newest_dump_age)
  if [[ -z $age ]] || ((age < 0 || age >= BACKUP_INTERVAL_SECONDS)); then
    echo 0
  else
    echo $((BACKUP_INTERVAL_SECONDS - age))
  fi
}

# Bash runs traps during `wait` but not during a foreground command, so this
# lets the container stop at once.
interruptible() {
  "$@" &
  wait "$!"
}

run_schedule() {
  local pause
  trap 'log "stopping"; exit 0' TERM INT
  log "keeping $BACKUP_KEEP dumps, one every $BACKUP_INTERVAL_SECONDS s"
  while true; do
    pause=$(seconds_until_due)
    if ((pause > 0)); then
      log "next dump in $pause s"
      interruptible sleep "$pause"
    # A separate process, so scheduled and manual dumps run the same way.
    elif ! interruptible "$BASH" "$0" now; then
      log "ERROR: the dump failed; older dumps are kept;" \
        "trying again in $BACKUP_INTERVAL_SECONDS s"
      interruptible sleep "$BACKUP_INTERVAL_SECONDS"
    fi
  done
}

# Allows half an interval for a slow dump before calling the newest one old.
check_health() {
  local age
  age=$(newest_dump_age)
  [[ -n $age ]] || die "there is no dump yet"
  ((age >= 0)) || die "every dump is from the future: the clock was set back"
  ((age <= BACKUP_INTERVAL_SECONDS * 3 / 2)) || die "the newest dump is $age s old"
}

check_settings
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
case ${1:-} in
  schedule) run_schedule ;;
  now) write_dump ;;
  verify) verify_dump ;;
  health) check_health ;;
  *) die "usage: backup.sh schedule|now|verify|health" ;;
esac
