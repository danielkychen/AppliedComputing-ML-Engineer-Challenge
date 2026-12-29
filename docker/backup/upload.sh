#!/bin/sh
# Copies finished dumps to object storage with rclone, on a schedule.
#
#   upload.sh schedule   copy new dumps every BACKUP_UPLOAD_INTERVAL_SECONDS
#   upload.sh health     fail when the last successful copy is too old
#
# compose/backup-upload.yml runs this in the rclone image, which has a POSIX
# shell only. Nothing is ever deleted from the destination.
set -eu

# Lives on tmpfs, so a restarted container has to prove itself again.
last_upload=${TMPDIR:-/tmp}/last-upload

log() {
  printf '%s backup-upload: %s\n' "$(date -u +%FT%TZ)" "$*" >&2
}

die() {
  log "ERROR: $*"
  exit 1
}

check_settings() {
  : "${BACKUP_DIR:?}"
  case ${BACKUP_UPLOAD_INTERVAL_SECONDS:-} in
    '' | 0* | *[!0-9]* | ?????????*) valid= ;;
    *) valid=1 ;;
  esac
  if [ -z "$valid" ] || [ "$BACKUP_UPLOAD_INTERVAL_SECONDS" -lt 60 ]; then
    die "BACKUP_UPLOAD_INTERVAL_SECONDS must be a whole number of at least 60," \
      "not '${BACKUP_UPLOAD_INTERVAL_SECONDS:-}'"
  fi
  # Without a remote name, rclone would copy to a path inside this container.
  case ${BACKUP_UPLOAD_DEST:-} in
    [!:/]*:?*) ;;
    *) die "BACKUP_UPLOAD_DEST must look like remote:bucket/path," \
      "not '${BACKUP_UPLOAD_DEST:-}'" ;;
  esac
}

# The shell runs traps during `wait` but not during a foreground command, so
# this lets the container stop at once.
interruptible() {
  "$@" &
  wait "$!"
}

run_schedule() {
  trap 'log "stopping"; exit 0' TERM INT
  log "copying dumps to $BACKUP_UPLOAD_DEST every $BACKUP_UPLOAD_INTERVAL_SECONDS s"
  while true; do
    # One transfer at a time keeps memory use small.
    if interruptible rclone copy "$BACKUP_DIR" "$BACKUP_UPLOAD_DEST" \
      --include 'catalog-*.dump' --transfers 1 --stats 0 --log-level INFO; then
      touch "$last_upload"
    else
      log "ERROR: the upload failed;" \
        "trying again in $BACKUP_UPLOAD_INTERVAL_SECONDS s"
    fi
    interruptible sleep "$BACKUP_UPLOAD_INTERVAL_SECONDS"
  done
}

# Allows half an interval for a slow upload before calling the last one old.
check_health() {
  [ -e "$last_upload" ] || die "no upload has succeeded yet"
  age=$(($(date +%s) - $(stat -c %Y "$last_upload")))
  [ "$age" -le $((BACKUP_UPLOAD_INTERVAL_SECONDS * 3 / 2)) ] ||
    die "the last successful upload was $age s ago"
}

check_settings
case ${1:-} in
  schedule) run_schedule ;;
  health) check_health ;;
  *) die "usage: upload.sh schedule|health" ;;
esac
