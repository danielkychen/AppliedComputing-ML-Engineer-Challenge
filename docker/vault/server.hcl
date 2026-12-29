# OpenBao server for compose/vault.yml (docs/ops/vault.md).

# The `vaultdata` volume.
storage "file" {
  path = "/openbao/file"
}

# Only reachable on the internal `vault` network.
listener "tcp" {
  address     = "0.0.0.0:8200"
  tls_disable = true
}

api_addr = "http://vault:8200"
ui       = false
