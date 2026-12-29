#!/bin/sh
# Runs inside the `vault` container of compose/vault.yml.
#
#   vault.sh health         Succeeds while the server answers, sealed or not.
#   vault.sh cli ARGS...    Runs `bao ARGS...`. The first line of stdin is the
#                           token (blank for none); the rest goes to bao's
#                           stdin. Tokens and values stay off the command line.
set -eu

command=${1:-}
[ $# -eq 0 ] || shift

case "$command" in
health)
    status=0
    bao status >/dev/null 2>&1 || status=$?
    # 2 means sealed or not yet initialised.
    [ "$status" -eq 0 ] || [ "$status" -eq 2 ]
    ;;
cli)
    IFS= read -r BAO_TOKEN || true
    if [ -n "$BAO_TOKEN" ]; then
        export BAO_TOKEN
    else
        unset BAO_TOKEN
    fi
    exec bao "$@"
    ;;
*)
    echo "usage: vault.sh health | cli ARGS..." >&2
    exit 64
    ;;
esac
