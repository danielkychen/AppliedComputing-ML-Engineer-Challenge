#!/bin/sh
# Start Redis with the password from the redis_password secret.
#
#   start.sh redis-server [options...]
#       Write a requirepass config to /tmp/redis.conf, then start redis-server
#       with that file and the options through the image's entrypoint, which
#       switches to the redis user.
#   start.sh health
#       Ping Redis with that password.
#
# The password is never printed or passed as an argument.
set -eu

password_file=/run/secrets/redis_password
config_file=/tmp/redis.conf

fail() {
  echo "redis_password secret $1" >&2
  exit 64
}

[ -f "$password_file" ] && [ -r "$password_file" ] || fail "is missing or unreadable"

# The trailing x keeps command substitution from stripping every newline.
password=$(cat "$password_file"; printf x)
password=${password%x}
newline='
'
carriage_return=$(printf '\r')
# Strip one trailing line ending, as REDIS_PASSWORD_FILE does in the API.
case $password in
  *"$carriage_return$newline") password=${password%??} ;;
  *"$newline" | *"$carriage_return") password=${password%?} ;;
esac
[ -n "$password" ] || fail "is empty"
case $password in
  *"$newline"* | *"$carriage_return"*) fail "must hold a single line" ;;
esac

if [ "${1:-}" = health ]; then
  REDISCLI_AUTH=$password
  export REDISCLI_AUTH
  # redis-cli can exit 0 on an error reply, so check the reply itself.
  reply=$(redis-cli ping)
  [ "$reply" = PONG ]
  exit
fi

if [ "${1:-}" != redis-server ]; then
  echo "usage: start.sh redis-server [options...] | start.sh health" >&2
  exit 64
fi
shift

# Escape backslashes and double quotes for a quoted Redis config value.
escaped=
rest=$password
while [ -n "$rest" ]; do
  char=${rest%"${rest#?}"}
  rest=${rest#?}
  case $char in
    \\ | \") escaped="$escaped\\$char" ;;
    *) escaped="$escaped$char" ;;
  esac
done

# Keep the caller's umask for the image's entrypoint.
(
  umask 077
  printf 'requirepass "%s"\n' "$escaped" >"$config_file"
)
if [ "$(id -u)" = 0 ]; then
  chown redis "$config_file"
fi

exec docker-entrypoint.sh redis-server "$config_file" "$@"
