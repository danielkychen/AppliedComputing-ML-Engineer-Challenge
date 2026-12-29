# Published images

Every push to `main` builds the images, scans them, and publishes them to the GitHub Container Registry (GHCR). The `images` override makes the production stack run those images, so the host doesn't build anything.

## Deploy published images

1. Pick a commit from `main` whose [release run](https://github.com/danielkychen/AppliedComputing-ML-Engineer-Challenge/actions/workflows/release.yml) and CI are both green. Publishing doesn't wait for the tests.
2. Check that commit out on the host. The Compose files, monitoring configuration and Make targets still come from the checkout, and they should match the images.
3. Start the stack:

   ```bash
   export COMPOSE_EXTRAS=images
   IMAGE_TAG=$(git rev-parse HEAD) make prod-up
   ```

The first time, follow the [deployment guide](../deployment.md#deploy) and use this command in step 5. If the packages are private, [log in](#log-in-to-pull-private-images) first.

Set `IMAGE_TAG` in `.env` to avoid typing it every time. With the override on, every command needs it, and Compose stops with an error if it is missing. The override adds no services, so `make prod-down` also works without it. **`make prod-up` without the override builds on the host again.**

Combine it with other overrides as usual, for example `COMPOSE_EXTRAS=images,tls`.

| Setting | Default | Purpose |
| --- | --- | --- |
| `IMAGE_TAG` | None, required | Full commit SHA, or a version tag such as `v1.2.0` |
| `IMAGE_REGISTRY` | `ghcr.io/danielkychen/appliedcomputing-ml-engineer-challenge` | Where to pull from, for a fork or a mirror. Must be lowercase |

**Production only.** With `make api-up`, Compose stops with `service "migrate" refers to undefined secret postgres_password` and starts nothing, because only the production stack has a `migrate` service. The local stack always builds from your checkout.

## What is published

| Image | Used by |
| --- | --- |
| `ml-api` | The API and the one-shot `migrate` container |
| `worker` | The batch workers |
| `gateway` | Nginx |

- **Tags:** the full commit SHA. Pushing a Git tag that starts with `v` also publishes that name. There is no `latest`, so a deployment always names what it runs.
- **Platform:** `linux/amd64` only.
- **Contents:** code and its dependencies. There are no trained models and no secrets: bundles come from the `serving-bundles` volume and secrets from files, both at run time.
- **A SHA tag can be replaced** by a new build of the same commit, when its release run is repeated or a version tag is added to it. The code is the same, but system packages may be newer. A host keeps the image it already has. To fetch the new one, run `prod -f compose/images.yml pull` with the [`prod` shortcut](../deployment.md#deploy), then `make prod-up`.

## Roll back

Set `IMAGE_TAG` to the earlier SHA and start the stack again:

```bash
COMPOSE_EXTRAS=images IMAGE_TAG=<earlier SHA> make prod-up
```

If the Compose files changed in between, check out the earlier commit too. Only commits that were published have images; for older ones, build on the host.

**The database schema doesn't roll back.** Migrations only go forward.

- **Same schema in both versions:** the rollback just works.
- **The newer version added a migration:** the earlier image doesn't know that revision. Its `migrate` container fails after the old containers have been stopped, so **the API is down** until you either go back to the newer version or [restore a database dump](../deployment.md#backups) from before the migration, which loses everything recorded since.

To see whether a migration was added, run this before you roll back. No output means the schema is the same:

```bash
git diff --stat <earlier SHA> <current SHA> -- alembic/versions
```

Take a dump before you deploy a version that adds a migration.

## Log in to pull private images

Public packages need no login. For private ones, create a [personal access token (classic)](https://github.com/settings/tokens/new?scopes=read:packages) with only the `read:packages` scope and an expiry date. Then, on the host:

```bash
read -rs GHCR_TOKEN
printf %s "$GHCR_TOKEN" | docker login ghcr.io -u <GitHub user> --password-stdin
unset GHCR_TOKEN
```

Docker keeps the token in `~/.docker/config.json`, unencrypted unless you set up a credential helper. Run `docker logout ghcr.io` to remove it.

**Public or private** is set per package on GitHub, under the package's settings. A package that has been made public can't be made private again.

## When the scan fails

[Trivy](https://trivy.dev) fails the run if an image contains a secret, or a HIGH or CRITICAL vulnerability that has a fix. Nothing is published until the scan passes. The log lists each finding with the version that fixes it.

| Where | Fix |
| --- | --- |
| Alpine packages in `gateway` | Run the release again: each build installs the current updates. If that isn't enough, raise the Nginx version in `docker/gateway/Dockerfile` |
| Debian packages in `ml-api` and `worker` | Run the release again once `python:3.12-slim-bookworm` has been rebuilt |
| Python packages | `uv lock --upgrade-package <name>`, then `make requirements` |

If a finding can't be fixed yet and doesn't affect this project, add it to a [`.trivyignore.yaml`](https://trivy.dev/latest/docs/configuration/filtering/#trivyignoreyaml) with a reason (`statement`) and an expiry date (`expired_at`), and pass the file to the scan steps with `trivyignores`. There are no exceptions today.

A pull request that changes a Dockerfile, the dependencies or the workflow is built and scanned too, but never published.
