# MLflow server

By default, runs go to a SQLite file and a folder under `models/mlflow/`. The optional MLflow server keeps them in Postgres and an S3-compatible object store ([SeaweedFS](https://github.com/seaweedfs/seaweedfs)) instead, so several checkouts or people can share one history. Nothing changes until you point a job at it.

## Start it

```bash
make mlflow-up
export MLFLOW_TRACKING_URI=http://localhost:5000
make train CONFIG=configs/train/resnet50_cifar100_smoke.yml
```

The web interface is at `http://localhost:5000`. Set the variable in every shell that runs jobs; without it, they use the local files again. Export it rather than relying on `.env`, which only some commands load.

`make mlflow-down` removes the containers and keeps the data. It is a stack of its own, named `ml-mlflow`, so it doesn't touch the local or production stack. For the same reason, don't pass it to `COMPOSE_EXTRAS`.

**Existing runs are not moved.** They stay in `models/mlflow/`, and unsetting `MLFLOW_TRACKING_URI` brings them back.

## Use a separate catalog database

The Postgres catalog stores MLflow run ids and versions such as `models:/resnet50/1`, but not which server they came from. A new server counts versions from 1 again. With one catalog for both, a new `models:/resnet50/1` looks the same as an old one, and `make validate` or `make ab_test` could promote the wrong model.

So give jobs that use the server their own catalog, by pointing `DATABASE_URL` at an empty database, and run `make db-init` and `make dataset-seed` on it.

## Settings

Put these in `.env`. [`compose/mlflow.env.example`](../../compose/mlflow.env.example) describes them all.

| Setting | Default | Purpose |
| --- | --- | --- |
| `MLFLOW_PORT` | 5000 | Host port, on `127.0.0.1` only |
| `MLFLOW_POSTGRES_PASSWORD` | `mlflow` | Password between the server and its Postgres |
| `MLFLOW_STORAGE_SECRET_KEY` | `mlflow-local` | Key between the server and the object store |
| `MLFLOW_SERVER_ALLOWED_HOSTS` | localhost and private addresses | Host names the server answers to |
| `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS` | localhost | Websites that may send changes |
| `MLFLOW_WORKERS` | 2 | Server processes, about 250 MB each |

The default passwords are for local use only.

## Where artifacts go

Clients send artifacts to the MLflow server, which passes them to the object store. Only the server has the storage credentials.

This applies when the tracking URI is `http://` or `https://` and no artifact root is set. If you set `MLFLOW_ARTIFACT_ROOT`, or `artifact_root` in `configs/mlflow.yml`, that location always wins: clients then write to it directly and need their own access to it. A local folder there works only for jobs on the same machine.

MLflow fixes the location when it creates an experiment. Changing the setting later affects new experiments only.

## Before you share it

**The server has no login.** Anyone who can reach it can read, change and delete every run and model. That is why it listens on `127.0.0.1` only, and Postgres and the object store have no host port.

To use it from another machine, an SSH tunnel is the simplest option:

```bash
ssh -N -L 5000:127.0.0.1:5000 you@mlflow-host
```

To give a team access, put a reverse proxy with **HTTPS and a login** in front of it, on the same host:

1. Set your own `MLFLOW_POSTGRES_PASSWORD` and `MLFLOW_STORAGE_SECRET_KEY` before the first start.
2. Forward the proxy to `127.0.0.1:5000`. Leave the port on loopback, so nobody can go around the proxy.
3. Set `MLFLOW_SERVER_ALLOWED_HOSTS=mlflow.example.com` and `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS=https://mlflow.example.com`, then run `make mlflow-up` again. Without them the server answers 403 to the public name.
4. For HTTP basic authentication, clients set `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`. For a bearer token, they set `MLFLOW_TRACKING_TOKEN`.

The host and origin checks stop a website you visit from reaching the server through your browser. They don't replace a login, so don't set either to `*`.

## Data, backups and passwords

| Volume | Holds |
| --- | --- |
| `ml-mlflow_mlflow-db` | Experiments, runs, metrics and the model registry |
| `ml-mlflow_mlflow-artifacts` | Artifact files |
| `ml-mlflow_mlflow-tmp` | Temporary files during uploads and downloads |

Back up the first two together, with the stack stopped, because runs refer to files in the object store:

```bash
make mlflow-down
docker run --rm -v ml-mlflow_mlflow-db:/db:ro -v ml-mlflow_mlflow-artifacts:/artifacts:ro \
  -v "$HOME":/backup busybox:1.37 tar cf /backup/mlflow-backup.tar /db /artifacts
make mlflow-up
```

To delete everything, run `docker compose -p ml-mlflow -f compose/mlflow.yml down --volumes`.

The storage key can change at any restart. Postgres keeps the password it was first started with, so change it there too:

```bash
docker exec -it ml-mlflow-mlflow-db-1 psql -U mlflow -c '\password'
```

## Upgrade MLflow

The server and client versions must match, and a test fails while they differ. After an MLflow upgrade in `uv.lock`:

1. Run `make mlflow-requirements` and commit the result.
2. [Back up the data](#data-backups-and-passwords), and leave the stack stopped.
3. Run `make mlflow-db-upgrade`. The server refuses to start on an older database schema.
4. Run `make mlflow-up`.

## Good to know

- **If the server is down**, a job retries for several minutes and then fails. Training still keeps the checkpoint and its catalog record, but the run is missing from MLflow.
- **YOLO training logs a second run.** Ultralytics has its own MLflow logging and follows `MLFLOW_TRACKING_URI`, so the server also gets an experiment named after the output folder. Jobs in this project don't read it. `yolo settings mlflow=False` turns it off.
