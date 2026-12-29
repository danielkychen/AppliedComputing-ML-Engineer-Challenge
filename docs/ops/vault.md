# OpenBao vault

The optional `vault` service keeps the production secrets in [OpenBao](https://openbao.org/). An OpenBao agent renders them into the files in `SECRETS_DIR`, which the production services read as before.

> **The setup here is for trying OpenBao locally.** `make vault-up` keeps the unseal key on the same host as the vault. A real deployment should use auto-unseal and keep the unseal material off the host; see [Real deployments](#real-deployments).

## Turn it on

Run every command from the repository root.

**1. Start OpenBao:**

```bash
make vault-up
```

The first run initialises OpenBao and saves its unseal key and root token in `.vault/ml-prod/init.json`, which git ignores. Later runs unseal it again. Keep a copy of that file somewhere safe: without it, nobody can open the vault.

**2. Store the secrets:**

```bash
make vault-seed
```

For each secret that `docker-compose.prod.yml` declares:

- **Already in OpenBao:** it is kept.
- **A file exists in `SECRETS_DIR`:** its contents are stored unchanged.
- **Neither:** it is generated as [`make secrets`](../deployment.md#deploy) would. New API keys are printed once.

The agent then renders every stored secret, and the missing files are written into `SECRETS_DIR`. The folder gets mode `700` and the files `644`.

**3. Start production with the vault:**

```bash
COMPOSE_EXTRAS=vault make prod-up
```

Compose reads the secret files when it creates the containers, so run `make vault-seed` before `make prod-up`. Pass the same `COMPOSE_EXTRAS` to `make prod-down`. `make vault-down` stops OpenBao alone. Its data stays in the `vaultdata` volume.

Both `make vault-up` and `make vault-seed` are safe to run again. `make vault-up` also restores any secret file that was deleted.

## The webhook URL for alerts

`alert_webhook_url` defaults to `/dev/null`, so it is skipped. To use one, set `ALERT_WEBHOOK_URL_FILE=./secrets/alert_webhook_url` and `ALERT_RECEIVER` in `.env` and run `make vault-seed`. Write the URL into the new empty file and run `make vault-seed` again to store it. Other secrets that you supply yourself work the same way.

## Changing a secret

If a file and OpenBao disagree, both commands stop and change nothing. To keep the file's value:

```bash
make vault-seed VAULT_REPLACE=api_keys
```

To take OpenBao's value instead, move the file away and run `make vault-up`. Then restart the services that read the secret, as [Configuration and secrets](../deployment.md#configuration-and-secrets) describes. Changing `postgres_password` also needs an `ALTER ROLE` in Postgres.

If `postgres_password` is missing everywhere while the database volume already exists, `make vault-seed` refuses to generate a new one. Put the existing password in `SECRETS_DIR/postgres_password` first.

## After a restart

OpenBao starts sealed after a reboot or a container restart. The production services keep working from the rendered files. Run `make vault-up` before you use the vault again.

## How it works

- **Storage:** OpenBao's `file` backend in the `vaultdata` volume. Each secret is stored base64-encoded under `ml-api/<name>`, so the rendered file matches the original byte for byte. `docker/vault/secret.tmpl` is the template that decodes it.
- **Agent:** `vault-agent` runs once for each command, with a read-only token that expires after five minutes. It renders into memory, and `scripts/vault.py` writes the files, so no service mounts a host folder.
- **Network:** both services sit on their own internal network, with no published port.
- **Version:** OpenBao 2.6 is the last release line with the `file` backend. Moving to 2.7 or later means migrating the data to another backend, such as Raft.

The targets use the production project, `PROD_PROJECT`. Each project has its own folder under `.vault/`.

## Settings

| Setting | Default | Purpose |
| --- | --- | --- |
| `SECRETS_DIR` | `./secrets` | Folder for the rendered files |
| `VAULT_CPUS`, `VAULT_MEMORY` | 0.5, 256M | Resource limits of OpenBao |
| `VAULT_AGENT_CPUS`, `VAULT_AGENT_MEMORY` | 0.25, 128M | Resource limits of the agent |

## Backups

The database dumps don't include the vault. Back up the `vaultdata` volume and keep `.vault/ml-prod/init.json` apart from it. If the volume is lost, `make vault-up` stops instead of starting an empty vault. To start over on purpose, move `.vault/ml-prod/` away.

## Real deployments

Anyone who can read `.vault/` and the `vaultdata` volume can read every secret. For a real deployment:

- Use **auto-unseal** with a key management service or an HSM, through a `seal` stanza in the OpenBao configuration.
- Keep the unseal material off the host. Recovery keys belong with separate people, not in `.vault/`.
- Replace the root token with a limited one, and revoke the root token.
- Enable TLS on the listener.

`make vault-up` and `make vault-seed` expect the local setup, so an auto-unsealed vault needs its own way to sign in.
