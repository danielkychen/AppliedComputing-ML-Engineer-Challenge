{{- define "ml-api.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "ml-api.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 50 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 50 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 50 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{- define "ml-api.selectorLabels" -}}
app.kubernetes.io/name: {{ include "ml-api.name" .root }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/component: {{ .component }}
{{- end }}

{{- define "ml-api.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .root.Chart.Name .root.Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{ include "ml-api.selectorLabels" . }}
app.kubernetes.io/version: {{ .root.Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .root.Release.Service }}
{{- end }}

{{/* Image of the api or worker component. */}}
{{- define "ml-api.image" -}}
{{- $image := .root.Values.image }}
{{- $repository := .image.repository }}
{{- if $image.registry }}
{{- $repository = printf "%s/%s" (trimSuffix "/" $image.registry) $repository }}
{{- end }}
{{- $tag := required "image.tag is required" (default $image.tag .image.tag) }}
{{- printf "%s:%s" $repository (toString $tag) }}
{{- end }}

{{- define "ml-api.imagePullSecrets" -}}
{{- with .Values.image.pullSecrets }}
imagePullSecrets:
{{- range . }}
  - name: {{ . | quote }}
{{- end }}
{{- end }}
{{- end }}

{{- define "ml-api.podSecurityContext" -}}
securityContext:
  runAsNonRoot: true
  runAsUser: {{ . }}
  runAsGroup: {{ . }}
  fsGroup: {{ . }}
  seccompProfile:
    type: RuntimeDefault
{{- end }}

{{- define "ml-api.containerSecurityContext" -}}
securityContext:
  allowPrivilegeEscalation: false
  readOnlyRootFilesystem: true
  runAsNonRoot: true
  capabilities:
    drop: [ALL]
{{- end }}

{{/* A projected volume with the named secret files. */}}
{{- define "ml-api.secretsVolume" -}}
{{- $secrets := .root.Values.secrets -}}
- name: secrets
  projected:
    defaultMode: {{ $secrets.defaultMode }}
    sources:
    {{- range $file, $entry := .files }}
    {{- $ref := index $secrets $entry }}
    - secret:
        name: {{ required "secrets.name is required" (default $secrets.name $ref.secretName) | quote }}
        items:
          - key: {{ required (printf "secrets.%s.key is required" $entry) $ref.key | quote }}
            path: {{ $file }}
    {{- end }}
{{- end }}

{{- define "ml-api.secretsMount" -}}
- name: secrets
  mountPath: /run/secrets
  readOnly: true
{{- end }}

{{- define "ml-api.databaseHost" -}}
{{- if .Values.postgres.enabled }}
{{- printf "%s-postgres" (include "ml-api.fullname" .) }}
{{- else }}
{{- required "database.external.host is required unless postgres.enabled is true" .Values.database.external.host }}
{{- end }}
{{- end }}

{{- define "ml-api.databasePort" -}}
{{- if .Values.postgres.enabled }}5432{{ else }}{{ .Values.database.external.port }}{{ end }}
{{- end }}

{{/* Password-less database URL for .user. */}}
{{- define "ml-api.databaseUrl" -}}
{{- $db := .root.Values.database }}
{{- $url := printf "postgresql+psycopg://%s@%s:%s/%s" (urlquery .user) (include "ml-api.databaseHost" .root) (include "ml-api.databasePort" .root) (urlquery $db.name) }}
{{- if and (not .root.Values.postgres.enabled) $db.external.params }}
{{- $params := trimPrefix "?" $db.external.params }}
{{- if contains "password" (lower $params) }}
{{- fail "database.external.params must not hold a password; use secrets" }}
{{- end }}
{{- $url = printf "%s?%s" $url $params }}
{{- end }}
{{- $url }}
{{- end }}

{{/* Fails when a URL carries a password. */}}
{{- define "ml-api.checkNoPassword" -}}
{{- range splitList ";" (toString .url) }}
{{- if regexMatch "^[A-Za-z0-9+.-]+://[^/@]*:[^/@]*@" . }}
{{- fail (printf "%s must not hold a password; use secrets" $.name) }}
{{- end }}
{{- end }}
{{- end }}

{{- define "ml-api.redisUrl" -}}
{{- if .Values.redis.enabled }}
{{- printf "redis://%s-redis:6379/0" (include "ml-api.fullname" .) }}
{{- else }}
{{- $url := required "redis.external.url is required unless redis.enabled is true" .Values.redis.external.url }}
{{- include "ml-api.checkNoPassword" (dict "name" "redis.external.url" "url" $url) }}
{{- $url }}
{{- end }}
{{- end }}

{{- define "ml-api.config" -}}
{{- $managed := list "DATABASE_URL" "DATABASE_PASSWORD_FILE" "DATABASE_ENABLED" "DATABASE_LOAD_DOTENV" "DATABASE_MIGRATE_ON_STARTUP" "API_KEY" "API_KEYS" "API_KEYS_FILE" "REDIS_URL" "REDIS_PASSWORD_FILE" "SERVING_MODELS_DIR" "PORT" "UVICORN_WORKERS" "FORWARDED_ALLOW_IPS" }}
{{- $data := dict }}
{{- range $key, $value := .Values.config }}
{{- if has $key $managed }}
{{- fail (printf "config.%s is set by the chart" $key) }}
{{- end }}
{{- if regexMatch "(PASSWORD|SECRET|TOKEN|API_KEY)" $key }}
{{- fail (printf "config.%s looks like a secret; secrets belong in a Kubernetes Secret" $key) }}
{{- end }}
{{- if not (kindIs "invalid" $value) }}
{{- $text := toString $value }}
{{- if and (kindIs "float64" $value) (eq $value (floor $value)) }}
{{- $text = printf "%.0f" $value }}
{{- end }}
{{- if $text }}
{{- if hasSuffix "_URL" $key }}
{{- include "ml-api.checkNoPassword" (dict "name" (printf "config.%s" $key) "url" $text) }}
{{- end }}
{{- if eq $key "CELERY_RESULT_BACKEND" }}
{{- include "ml-api.checkNoPassword" (dict "name" (printf "config.%s" $key) "url" $text) }}
{{- end }}
{{- $_ := set $data $key $text }}
{{- end }}
{{- end }}
{{- end }}
{{- $db := .Values.database }}
{{- if eq $db.owner $db.appUser }}
{{- fail "database.appUser must differ from database.owner" }}
{{- end }}
{{- $_ := set $data "DATABASE_URL" (include "ml-api.databaseUrl" (dict "root" . "user" $db.appUser)) }}
{{- $_ := set $data "DATABASE_PASSWORD_FILE" "/run/secrets/app_db_password" }}
{{- $_ := set $data "DATABASE_ENABLED" "true" }}
{{- $_ := set $data "DATABASE_LOAD_DOTENV" "false" }}
{{- $_ := set $data "DATABASE_MIGRATE_ON_STARTUP" "false" }}
{{- $_ := set $data "API_KEYS_FILE" "/run/secrets/api_keys" }}
{{- $_ := set $data "REDIS_URL" (include "ml-api.redisUrl" .) }}
{{- $_ := set $data "REDIS_PASSWORD_FILE" "/run/secrets/redis_password" }}
{{- $_ := set $data "SERVING_MODELS_DIR" "/app/serving/models" }}
{{- toYaml $data }}
{{- end }}

{{- define "ml-api.appSecrets" -}}
{{- include "ml-api.secretsVolume" (dict "root" . "files" (dict "api_keys" "apiKeys" "app_db_password" "appDbPassword" "redis_password" "redisPassword")) }}
{{- end }}

{{- define "ml-api.bundlesVolumes" -}}
{{- $bundles := .Values.bundles -}}
{{- if eq $bundles.source "volume" }}
- name: bundles
  persistentVolumeClaim:
    claimName: {{ required "bundles.volume.claimName is required" $bundles.volume.claimName | quote }}
    readOnly: true
{{- else if eq $bundles.source "objectStorage" }}
{{- $store := $bundles.objectStorage }}
- name: bundles
  emptyDir:
    sizeLimit: {{ $store.sizeLimit }}
- name: bundles-secret
  secret:
    secretName: {{ required "bundles.objectStorage.secretName is required" $store.secretName | quote }}
    defaultMode: {{ $.Values.secrets.defaultMode }}
    items:
      - key: {{ $store.secretKey | quote }}
        path: rclone_conf
- name: bundles-tmp
  emptyDir:
    sizeLimit: 64Mi
{{- else }}
{{- fail (printf "bundles.source must be volume or objectStorage, not %q" $bundles.source) }}
{{- end }}
{{- end }}

{{- define "ml-api.bundlesMount" -}}
- name: bundles
  mountPath: /app/serving/models
  readOnly: true
  {{- if and (eq .Values.bundles.source "volume") .Values.bundles.volume.subPath }}
  subPath: {{ .Values.bundles.volume.subPath | quote }}
  {{- end }}
{{- end }}

{{- define "ml-api.bundlesInit" -}}
{{- $store := .Values.bundles.objectStorage }}
{{- $remote := required "bundles.objectStorage.remote is required" $store.remote }}
{{- if not (regexMatch "^[^:/]+:.+" $remote) }}
{{- fail "bundles.objectStorage.remote must look like remote:bucket/path" }}
{{- end }}
initContainers:
  - name: load-bundles
    image: {{ $store.image | quote }}
    imagePullPolicy: IfNotPresent
    command:
      - /bin/sh
      - -c
      - |
        set -eu
        rclone copy "$BUNDLES_REMOTE" /bundles --stats 0
        if [ -z "$(find /bundles -mindepth 3 -maxdepth 3 \( -name metadata.json -o -name index.json \))" ]; then
          echo "No serving bundles found in $BUNDLES_REMOTE" >&2
          exit 1
        fi
    env:
      - name: BUNDLES_REMOTE
        value: {{ $remote | quote }}
      - name: RCLONE_CONFIG
        value: /run/secrets/rclone_conf
      - name: RCLONE_CACHE_DIR
        value: /tmp
      - name: HOME
        value: /tmp
    {{- include "ml-api.containerSecurityContext" . | nindent 4 }}
    resources:
      {{- toYaml $store.resources | nindent 6 }}
    volumeMounts:
      - name: bundles
        mountPath: /bundles
      - name: bundles-secret
        mountPath: /run/secrets
        readOnly: true
      - name: bundles-tmp
        mountPath: /tmp
{{- end }}

{{/* Scheduling and identity shared by the API and worker pods. */}}
{{- define "ml-api.appPod" -}}
{{- with .root.Values.serviceAccountName -}}
serviceAccountName: {{ . | quote }}
{{ end -}}
automountServiceAccountToken: {{ .root.Values.automountServiceAccountToken }}
enableServiceLinks: false
{{- with include "ml-api.imagePullSecrets" .root }}
{{ . }}
{{- end }}
{{ include "ml-api.podSecurityContext" 10001 }}
{{- with .component.nodeSelector }}
nodeSelector:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .component.tolerations }}
tolerations:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .component.affinity }}
affinity:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- if eq .root.Values.bundles.source "objectStorage" }}
{{ include "ml-api.bundlesInit" .root }}
{{- end }}
{{- end }}

{{- define "ml-api.appAnnotations" -}}
checksum/config: {{ include "ml-api.config" .root | sha256sum }}
{{- with .root.Values.bundles.revision }}
ml-api/bundles-revision: {{ toString . | quote }}
{{- end }}
{{- with .component.podAnnotations }}
{{ toYaml . }}
{{- end }}
{{- end }}

{{- define "ml-api.appVolumes" -}}
{{ include "ml-api.appSecrets" .root }}
{{ include "ml-api.bundlesVolumes" .root }}
- name: tmp
  emptyDir:
    sizeLimit: {{ .component.tmpSizeLimit }}
{{- end }}

{{- define "ml-api.appMounts" -}}
{{ include "ml-api.secretsMount" . }}
{{ include "ml-api.bundlesMount" . }}
- name: tmp
  mountPath: /tmp
{{- end }}
