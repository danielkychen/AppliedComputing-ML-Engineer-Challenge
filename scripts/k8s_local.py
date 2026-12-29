"""Bring the ml-api Helm chart up on a local kind cluster.

``make k8s-local`` runs ``python -m scripts.k8s_local``. It creates or reuses
a kind cluster, builds the ml-api and worker images and loads them, copies the
production secret files into a Kubernetes Secret, copies the serving bundles
onto a volume, installs the chart and, while the cluster's catalog is empty,
restores a catalog dump into it.

Every kubectl and helm command names the kind cluster's context, so no other
cluster is touched.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from scripts import make_secrets

REPO_ROOT = Path(__file__).resolve().parents[1]
CHART = REPO_ROOT / "deploy" / "helm" / "ml-api"
KIND_VALUES = CHART / "values-kind.yaml"
DEFAULT_CATALOG_DUMP = REPO_ROOT / "serving" / "catalog.dump"

RELEASE = "ml-api"
NAMESPACE = "ml-api"
SECRET_NAME = "ml-api-secrets"
SECRET_FILES = ("api_keys", "app_db_password", "postgres_password", "redis_password")
BUNDLES_CLAIM = "ml-serving-bundles"
LOADER_POD = "ml-bundles-loader"
LOADER_IMAGE = "busybox:1.37"
POSTGRES_POD = f"{RELEASE}-postgres-0"
TIMEOUT = "10m"
TOOLS = ("docker", "kind", "kubectl", "helm")
# Settings carried over from the shell or .env into the chart's config.
PASSED_SETTINGS = ("SERVING_FORMAT_OVERRIDES", "SERVING_VERSION_PINS")

_DUMP = 'pg_dump -Fc -U "$POSTGRES_USER" "$POSTGRES_DB"'
_COUNT_MODELS = (
    'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -tAc '
    '"SELECT count(*) FROM model_records"'
)
_RESET_DATABASE = (
    'dropdb --force -U "$POSTGRES_USER" "$POSTGRES_DB" && '
    'createdb -U "$POSTGRES_USER" "$POSTGRES_DB"'
)
_RESTORE = (
    "pg_restore --no-owner --no-acl --exit-on-error "
    '-U "$POSTGRES_USER" -d "$POSTGRES_DB"'
)
_STAGE = "rm -rf /bundles/.incoming && mkdir /bundles/.incoming"
_SWAP = (
    "set -e; cd /bundles; "
    "find . -mindepth 1 -maxdepth 1 ! -name .incoming -exec rm -rf {} +; "
    "find .incoming -mindepth 1 -maxdepth 1 -exec mv {} . \\; ; "
    "rmdir .incoming; find . -mindepth 1 -exec chmod a+rX {} +"
)


class LocalClusterError(Exception):
    """The local cluster can't be brought up."""


class Runner:
    """Runs commands from the repository root."""

    def run(
        self,
        command: Sequence[str],
        *,
        stdin: bytes | None = None,
        capture: bool = False,
    ) -> bytes:
        """Run ``command`` and return its output when ``capture`` is set."""
        try:
            result = subprocess.run(
                list(command),
                cwd=REPO_ROOT,
                input=stdin,
                stdout=subprocess.PIPE if capture else None,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise LocalClusterError(
                f"{' '.join(command[:3])} failed with exit code {exc.returncode}"
            ) from exc
        return result.stdout or b""

    def pipe(self, source: Sequence[str], target: Sequence[str]) -> None:
        """Send the output of ``source`` to ``target``."""
        with subprocess.Popen(
            list(source), cwd=REPO_ROOT, stdout=subprocess.PIPE
        ) as producer:
            consumer = subprocess.run(
                list(target), cwd=REPO_ROOT, stdin=producer.stdout, check=False
            )
            assert producer.stdout is not None
            producer.stdout.close()
        if producer.returncode or consumer.returncode:
            raise LocalClusterError(f"{source[0]} | {target[0]} failed")


class LocalCluster:
    """One kind cluster that runs the ml-api chart."""

    def __init__(self, name: str, runner: Runner) -> None:
        self.name = name
        self.context = f"kind-{name}"
        self.runner = runner

    def kubectl(self, *args: str) -> list[str]:
        """Return a kubectl command for this cluster's namespace."""
        return ["kubectl", "--context", self.context, "--namespace", NAMESPACE, *args]

    def apply(self, manifest: Mapping[str, Any]) -> None:
        """Create or update one Kubernetes object."""
        self.runner.run(
            self.kubectl("apply", "-f", "-"), stdin=json.dumps(manifest).encode()
        )

    def postgres(self, script: str, *, stdin: bytes | None = None) -> bytes:
        """Run a shell command in the cluster's Postgres pod."""
        flags = ["-i"] if stdin is not None else []
        return self.runner.run(
            self.kubectl("exec", *flags, POSTGRES_POD, "--", "sh", "-c", script),
            stdin=stdin,
            capture=True,
        )

    def exists(self) -> bool:
        """Return whether the kind cluster exists."""
        clusters = self.runner.run(["kind", "get", "clusters"], capture=True)
        return self.name in clusters.decode().split()

    def create(self) -> None:
        """Create the kind cluster."""
        self.runner.run(
            ["kind", "create", "cluster", "--name", self.name, "--wait", "120s"]
        )

    def load_images(self, tag: str) -> None:
        """Build the ml-api and worker images and load them into the cluster."""
        api, worker = f"ml-api:{tag}", f"worker:{tag}"
        self.runner.run(
            ["docker", "build", "-f", "docker/ml-api/Dockerfile", "-t", api, "."]
        )
        self.runner.run(
            [
                "docker",
                "build",
                "-f",
                "docker/worker/Dockerfile",
                "--build-arg",
                f"ML_API_IMAGE={api}",
                "-t",
                worker,
                ".",
            ]
        )
        self.runner.run(
            ["kind", "load", "docker-image", "--name", self.name, api, worker]
        )

    def ensure_namespace(self) -> None:
        """Create the namespace unless it exists."""
        manifest = {
            "apiVersion": "v1",
            "kind": "Namespace",
            "metadata": {"name": NAMESPACE},
        }
        self.runner.run(
            ["kubectl", "--context", self.context, "apply", "-f", "-"],
            stdin=json.dumps(manifest).encode(),
        )

    def copy_secrets(self, files: Mapping[str, Path]) -> None:
        """Store the secret files in the Secret that the chart references."""
        manifest = self.runner.run(
            self.kubectl(
                "create",
                "secret",
                "generic",
                SECRET_NAME,
                *(f"--from-file={name}={path}" for name, path in files.items()),
                "--dry-run=client",
                "-o",
                "yaml",
            ),
            capture=True,
        )
        self.runner.run(
            self.kubectl("apply", "--server-side", "--force-conflicts", "-f", "-"),
            stdin=manifest,
        )

    def copy_bundles(self, source: Path) -> None:
        """Replace the bundles on the cluster's volume with ``source``."""
        self.apply(
            {
                "apiVersion": "v1",
                "kind": "PersistentVolumeClaim",
                "metadata": {"name": BUNDLES_CLAIM},
                "spec": {
                    "accessModes": ["ReadWriteOnce"],
                    "resources": {"requests": {"storage": "2Gi"}},
                },
            }
        )
        delete = self.kubectl("delete", "pod", LOADER_POD, "--ignore-not-found")
        self.runner.run(delete)
        self.apply(loader_pod())
        try:
            self.runner.run(
                self.kubectl(
                    "wait",
                    "--for=condition=Ready",
                    f"pod/{LOADER_POD}",
                    "--timeout=180s",
                )
            )
            self.runner.run(self.kubectl("exec", LOADER_POD, "--", "sh", "-c", _STAGE))
            self.runner.pipe(
                ["tar", "-C", str(source), "-cf", "-", "."],
                self.kubectl(
                    "exec",
                    "-i",
                    LOADER_POD,
                    "--",
                    "tar",
                    "-xf",
                    "-",
                    "-C",
                    "/bundles/.incoming",
                ),
            )
            self.runner.run(self.kubectl("exec", LOADER_POD, "--", "sh", "-c", _SWAP))
        finally:
            self.runner.run(delete)

    def install(self, values: Mapping[str, Any]) -> None:
        """Install or upgrade the chart and wait until it is ready."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "values.yaml"
            path.write_text(yaml.safe_dump(dict(values)), encoding="utf-8")
            self.runner.run(
                [
                    "helm",
                    "upgrade",
                    "--install",
                    RELEASE,
                    str(CHART),
                    "--kube-context",
                    self.context,
                    "--namespace",
                    NAMESPACE,
                    "-f",
                    str(KIND_VALUES),
                    "-f",
                    str(path),
                    "--wait",
                    "--timeout",
                    TIMEOUT,
                ]
            )

    def has_catalog(self) -> bool:
        """Return whether the cluster's catalog holds any model."""
        return int(self.postgres(_COUNT_MODELS).decode().strip() or 0) > 0

    def restore_catalog(self, dump: bytes) -> None:
        """Replace the cluster's empty catalog with ``dump``."""
        for component in ("api", "worker"):
            self.runner.run(
                self.kubectl(
                    "scale", f"deployment/{RELEASE}-{component}", "--replicas=0"
                )
            )
        self.postgres(_RESET_DATABASE)
        self.postgres(_RESTORE, stdin=dump)

    def ensure_running(self) -> None:
        """Start any Deployment left scaled to zero and wait for both."""
        values = yaml.safe_load(KIND_VALUES.read_text(encoding="utf-8"))
        for component in ("api", "worker"):
            target = f"deployment/{RELEASE}-{component}"
            replicas = values[component]["replicas"]
            self.runner.run(self.kubectl("scale", target, f"--replicas={replicas}"))
            self.runner.run(
                self.kubectl("rollout", "status", target, f"--timeout={TIMEOUT}")
            )


def loader_pod() -> dict[str, Any]:
    """Return the short-lived pod that writes the bundles volume."""
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": LOADER_POD},
        "spec": {
            "restartPolicy": "Never",
            "terminationGracePeriodSeconds": 0,
            "automountServiceAccountToken": False,
            "securityContext": {
                "runAsUser": 10001,
                "runAsGroup": 10001,
                "fsGroup": 10001,
            },
            "containers": [
                {
                    "name": "loader",
                    "image": LOADER_IMAGE,
                    "command": ["sleep", "3600"],
                    "volumeMounts": [{"name": "bundles", "mountPath": "/bundles"}],
                }
            ],
            "volumes": [
                {
                    "name": "bundles",
                    "persistentVolumeClaim": {"claimName": BUNDLES_CLAIM},
                }
            ],
        },
    }


def find_bundles(env: Mapping[str, str]) -> Path:
    """Return the local serving bundles folder."""
    source = REPO_ROOT / (env.get("SERVING_MODELS_HOST_DIR") or "serving/models")
    source = source.resolve()
    if not any(source.glob("*/*/metadata.json")) and not any(
        source.glob("*/*/index.json")
    ):
        raise LocalClusterError(
            f"No serving bundles in {source}. Build them with make serving-bundle "
            "or download the trained models (see README.md)."
        )
    return source


def catalog_dump(runner: Runner, path: Path | None) -> bytes:
    """Return the catalog dump to restore into an empty cluster."""
    chosen = path or (DEFAULT_CATALOG_DUMP if DEFAULT_CATALOG_DUMP.is_file() else None)
    if chosen is not None:
        if not chosen.is_file():
            raise LocalClusterError(f"Catalog dump not found: {chosen}")
        content = chosen.read_bytes()
        if not content:
            raise LocalClusterError(f"Catalog dump is empty: {chosen}")
        return content
    try:
        dump = runner.run(
            ["docker", "compose", "exec", "-T", "postgres", "sh", "-c", _DUMP],
            capture=True,
        )
    except LocalClusterError as exc:
        raise LocalClusterError(
            "No catalog to copy. Start the local database with make db-up, or "
            "pass a dump with K8S_CATALOG_DUMP=<file>."
        ) from exc
    if not dump:
        raise LocalClusterError("The local database returned an empty dump.")
    return dump


def secret_files(env: Mapping[str, str]) -> dict[str, Path]:
    """Create missing production secret files and return the ones the chart uses."""
    if make_secrets.main([]) != 0:
        raise LocalClusterError("Couldn't create the secret files.")
    found = {
        secret.name: secret.path
        for secret in make_secrets.load_secret_files(env=env)
        if secret.path is not None
    }
    missing = [name for name in SECRET_FILES if name not in found]
    if missing:
        raise LocalClusterError(f"Secrets missing from Compose: {', '.join(missing)}")
    return {name: found[name] for name in SECRET_FILES}


def chart_values(env: Mapping[str, str], tag: str, revision: str) -> dict[str, Any]:
    """Return the values that change with each run."""
    config = {key: env[key] for key in PASSED_SETTINGS if env.get(key)}
    return {"image": {"tag": tag}, "bundles": {"revision": revision}, "config": config}


def bring_up(cluster: LocalCluster, env: Mapping[str, str], dump: Path | None) -> None:
    """Run every step that brings the chart up."""
    bundles = find_bundles(env)
    catalog = None
    if not cluster.exists():
        # Fail before building anything when there is no catalog to copy.
        catalog = catalog_dump(cluster.runner, dump)
    files = secret_files(env)
    if catalog is not None:
        cluster.create()
    tag = f"kind-{int(time.time())}"
    cluster.load_images(tag)
    cluster.ensure_namespace()
    cluster.copy_secrets(files)
    cluster.copy_bundles(bundles)
    cluster.install(chart_values(env, tag, tag))
    if not cluster.has_catalog():
        cluster.restore_catalog(catalog or catalog_dump(cluster.runner, dump))
    # The upgrade adopts the in-cluster Postgres, reapplies the app role's
    # grants after a restore and restarts the pods with the catalog.
    cluster.install(chart_values(env, tag, f"{tag}-ready"))
    cluster.ensure_running()


def main(argv: list[str] | None = None) -> int:
    """Bring up the chart on kind and say how to reach it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cluster", default="ml-api", help="kind cluster name")
    parser.add_argument("--catalog-dump", type=Path, help="pg_dump -Fc catalog dump")
    args = parser.parse_args(argv)

    missing = [tool for tool in TOOLS if shutil.which(tool) is None]
    if missing:
        print(f"error: install {', '.join(missing)} first", file=sys.stderr)
        return 1
    cluster = LocalCluster(args.cluster, Runner())
    try:
        env = make_secrets.compose_environment(REPO_ROOT, environ=os.environ)
        bring_up(cluster, env, args.catalog_dump)
    except (LocalClusterError, make_secrets.SecretsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        "\nThe chart is running. To reach the API:\n"
        f"  kubectl --context {cluster.context} -n {NAMESPACE} "
        f"port-forward svc/{RELEASE} 8000:80\n"
        "Then open http://localhost:8000/health and use the API key from "
        "make secrets.\n"
        f"To remove the cluster: kind delete cluster --name {cluster.name}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
