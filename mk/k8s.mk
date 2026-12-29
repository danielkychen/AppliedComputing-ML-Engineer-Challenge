# The ml-api Helm chart on a local kind cluster (docs/deployment.md#kubernetes).
.PHONY: k8s-local

K8S_CLUSTER ?= ml-api
# pg_dump -Fc file for an empty cluster. Blank uses serving/catalog.dump when
# it exists, else a dump of the local Compose Postgres.
K8S_CATALOG_DUMP ?=

k8s-local: ## Bring the ml-api Helm chart up on a local kind cluster (K8S_CLUSTER, K8S_CATALOG_DUMP)
	uv run python -m scripts.k8s_local --cluster "$(K8S_CLUSTER)"$(if $(K8S_CATALOG_DUMP), --catalog-dump "$(K8S_CATALOG_DUMP)")
