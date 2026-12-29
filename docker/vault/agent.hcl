# OpenBao agent for compose/vault.yml. agent.sh fills in WORK_DIR and adds one
# template per secret.

exit_after_auth = true

vault {
  address = "http://vault:8200"
}

auto_auth {
  method "token_file" {
    config = {
      token_file_path = "WORK_DIR/token"
    }
  }
}

template_config {
  exit_on_retry_failure = true
}
