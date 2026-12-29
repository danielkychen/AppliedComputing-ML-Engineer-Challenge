#!/usr/bin/env bash
# Scheduled deletion of old rows from the prediction log.
#
#   retention.sh schedule   prune at start, then once every interval
#   retention.sh health     fail when the last run failed or is overdue
#
# compose/retention.yml runs this in the ml-api image. Deleting, and checking
# PREDICTION_RETENTION_DAYS, is up to `python -m models.db prune-predictions`.
set -euo pipefail

# Present while the last finished run succeeded; its age is that run's age. A
# new container has none, so it prunes at once, which is safe to repeat.
readonly LAST_SUCCESS=${TMPDIR:-/tmp}/last-success
# What argparse exits with when it rejects an argument.
readonly USAGE_ERROR=2

log() {
  printf '%s retention: %s\n' "$(date -u +%FT%TZ)" "$*" >&2
}

die() {
  log "ERROR: $*"
  exit 1
}

check_settings() {
  [[ -n ${PREDICTION_RETENTION_DAYS:-} ]] ||
    die "set PREDICTION_RETENTION_DAYS to the days of predictions to keep;" \
      "there is no default, because older ones are deleted for good"
  local interval=${PREDICTION_RETENTION_INTERVAL_SECONDS:-}
  if ! [[ $interval =~ ^[1-9][0-9]{0,7}$ ]] || ((interval < 60)); then
    die "PREDICTION_RETENTION_INTERVAL_SECONDS must be a whole number of" \
      "at least 60, not '$interval'"
  fi
}

# Bash runs traps during `wait` but not during a foreground command, so this
# lets the container stop at once. A run cut short loses only its last batch.
interruptible() {
  "$@" &
  wait "$!"
}

prune() {
  local status=0
  # `=` keeps a value that starts with a dash from being read as an option.
  interruptible python -m models.db prune-predictions \
    --days="$PREDICTION_RETENTION_DAYS" || status=$?
  if ((status == 0)); then
    touch -- "$LAST_SUCCESS"
    return
  fi
  rm -f -- "$LAST_SUCCESS"
  # The settings can't change while the container runs.
  ((status != USAGE_ERROR)) || die "PREDICTION_RETENTION_DAYS was refused"
  log "ERROR: the run failed; trying again in" \
    "$PREDICTION_RETENTION_INTERVAL_SECONDS s"
}

run_schedule() {
  trap 'log "stopping"; exit 0' TERM INT
  log "keeping $PREDICTION_RETENTION_DAYS days of predictions," \
    "pruning every $PREDICTION_RETENTION_INTERVAL_SECONDS s"
  while true; do
    prune
    interruptible sleep "$PREDICTION_RETENTION_INTERVAL_SECONDS"
  done
}

# Allows half an interval for a slow run before calling it overdue.
check_health() {
  local age
  [[ -e $LAST_SUCCESS ]] || die "the last run failed, or none has finished yet"
  age=$(($(date +%s) - $(stat -c %Y -- "$LAST_SUCCESS")))
  ((age <= PREDICTION_RETENTION_INTERVAL_SECONDS * 3 / 2)) ||
    die "the last successful run was $age s ago"
}

check_settings
case ${1:-} in
  schedule) run_schedule ;;
  health) check_health ;;
  *) die "usage: retention.sh schedule|health" ;;
esac
