# HTTPS with Caddy

The `tls` override puts [Caddy](https://caddyserver.com/docs/) in front of the gateway. Caddy gets a certificate, renews it, and redirects HTTP to HTTPS. It works with the local and the production stack, and nothing changes while it is off.

## Start it

```bash
COMPOSE_EXTRAS=tls make api-up     # local stack
COMPOSE_EXTRAS=tls make prod-up    # production stack
```

The API is then at `https://localhost`. The gateway no longer publishes a port, so `http://localhost:8000` stops answering and `GATEWAY_PORT` has no effect.

Pass `COMPOSE_EXTRAS=tls` to every `make` command for that stack, including `api-down` and `prod-down`, or run `export COMPOSE_EXTRAS=tls` once. Without it, Compose doesn't know about the Caddy container and leaves it running. To go back to plain HTTP, stop the stack with the override, then start it without.

## Settings

Put these in `.env`. [`compose/tls.env.example`](../../compose/tls.env.example) describes them all.

| Setting | Default | Purpose |
| --- | --- | --- |
| `TLS_DOMAIN` | `localhost` | The one host name to serve |
| `TLS_HTTP_PORT` | 80 | Host port that redirects to HTTPS |
| `TLS_HTTPS_PORT` | 443 | Host port for HTTPS (TCP) and HTTP/3 (UDP) |
| `CADDY_CPUS`, `CADDY_MEMORY` | 0.25, 128 MiB | Container limits |

If 80 or 443 is taken on your laptop:

```bash
TLS_HTTP_PORT=8080 TLS_HTTPS_PORT=8443 COMPOSE_EXTRAS=tls make api-up
```

The API is then at `https://localhost:8443`.

## Use a public domain

1. Point the domain's DNS `A` record at the host.
2. Open TCP ports 80 and 443 to the internet. Let's Encrypt connects to them to check that you control the domain. Also open UDP 443 if you want HTTP/3; clients fall back to HTTP/2 without it.
3. Set `TLS_DOMAIN=api.example.com` and start the stack.

The first certificate usually takes a few seconds, and the container can be healthy before it arrives. If HTTPS doesn't work, read Caddy's log:

```bash
docker logs ml-prod-caddy-1
```

Certificates, their private keys and the Let's Encrypt account are in the `caddydata` volume. Keep it: Let's Encrypt limits how many certificates you can request for the same name each week.

## Trust the local certificate

For `localhost`, Caddy signs the certificate with its own authority, which your machine doesn't know. `curl` and browsers reject it until you tell them about it. Copy the authority's root certificate out of the container:

```bash
docker compose -f docker-compose.yml -f compose/tls.yml \
  cp caddy:/data/caddy/pki/authorities/local/root.crt ~/caddy-local-root.crt
```

Then name it in each request:

```bash
curl --cacert ~/caddy-local-root.crt https://localhost/health
```

Python's `requests` takes the same file as `verify="/home/you/caddy-local-root.crt"`.

This checks the certificate properly and affects only that one command. Avoid `curl -k`: it accepts any certificate from anyone, and it tends to be copied into scripts that later call a real server. Adding the root to your system or browser trust store also works, but then your machine trusts everything signed with the key in the `caddydata` volume, so remove it when you're done.

Deleting the volume creates a new authority, and you need to copy the root again.

## How client addresses are kept

The gateway limits each client address to 20 requests per second. Behind a proxy, it has to read the client's address from a header, and a client must not be able to choose that address.

| Hop | What it trusts | What it passes on |
| --- | --- | --- |
| Caddy | Nobody. It discards `X-Forwarded-*` headers that the client sent | The address and scheme of the connection it accepted |
| Gateway | `X-Forwarded-For` and `X-Forwarded-Proto` from private addresses | The client's address and `https` |
| API | The same headers from private addresses | `https` in the links it returns, such as a batch job's `Location` |

Docker chooses the network's addresses when it creates it, so the gateway and the API trust all the private ranges instead of one subnet. A fixed subnet would be narrower, but it could clash with other networks on the host and would stop two stacks from running side by side. Trusting the ranges is safe because neither service publishes a port here: only containers on their own networks can connect. Don't publish the gateway's port while the override is on, because a client on a private address could then pick its own address.

Without the override, clients connect to the gateway directly and it ignores these headers.

Two setups hide the client's address before Caddy sees it, so those clients **share one limit**:

- **IPv6:** Docker's networks are IPv4 only by default, and Docker relays IPv6 connections from its own address. Publish only an `A` record, or enable IPv6 on the `frontend` network.
- **Docker Desktop and rootless Docker:** these relay every connection. That is fine for local use; run production on Docker Engine on Linux.

The same happens if a load balancer or CDN sits in front of Caddy, because Caddy then sees that proxy as the client. Let it terminate TLS instead of using this override, and follow [TLS and client addresses](../deployment.md#tls-and-client-addresses).

## Change the Caddy configuration

Edit `docker/caddy/Caddyfile`, then recreate the container. Caddy's admin API is off, so `caddy reload` doesn't work.

```bash
docker compose -f docker-compose.yml -f compose/tls.yml up -d --force-recreate --no-deps caddy
```

CI validates the Caddyfile and the Nginx config on every pull request.
