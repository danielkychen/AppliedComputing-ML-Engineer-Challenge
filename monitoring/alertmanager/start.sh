#!/bin/sh
# Write /tmp/alertmanager.yml with the chosen receiver, then run the arguments.
#
# ALERT_RECEIVER is sink (default), slack or webhook. The last two post to the
# URL in the alert_webhook_url secret. Without a URL there, alerts go to the
# sink. The URL itself is never printed: Alertmanager reads it from the file.
set -eu

url_file=/run/secrets/alert_webhook_url
receiver="${ALERT_RECEIVER:-sink}"

case "$receiver" in
  sink) ;;
  slack | webhook)
    if ! grep -q '[^[:space:]]' "$url_file" 2>/dev/null; then
      echo "ALERT_RECEIVER is $receiver, but the alert_webhook_url secret is" \
        "missing, empty or unreadable (see ALERT_WEBHOOK_URL_FILE)." \
        "Sending alerts to the sink instead." >&2
      receiver=sink
    fi
    ;;
  *)
    echo "ALERT_RECEIVER must be sink, slack or webhook, got '$receiver'" >&2
    exit 64
    ;;
esac

sed "s/^  receiver: sink\$/  receiver: $receiver/" \
  "$(dirname "$0")/alertmanager.yml" >/tmp/alertmanager.yml
echo "Sending alerts to the $receiver receiver" >&2

exec "$@"
