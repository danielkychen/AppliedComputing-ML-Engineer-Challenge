# Nginx API gateway. Proxies public traffic to ml-api:8000.
# TLS termination is a production step (see nginx.conf and docs/deployment.md).

# 1.27.3+ is required for upstream `server ... resolve` (OSS).
FROM nginx:1.30.9-alpine

# Security fixes released since the base image was built. Nginx itself is
# pinned by the base image, so its version doesn't change.
RUN apk upgrade --no-cache

# Replace the default config with the gateway config (http-level maps/logs).
RUN rm -f /etc/nginx/conf.d/default.conf
COPY nginx.conf /etc/nginx/nginx.conf

EXPOSE 80

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=5 \
    CMD wget -q --spider http://127.0.0.1/nginx-health || exit 1

CMD ["nginx", "-g", "daemon off;"]
