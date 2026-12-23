# The one public entry of the project (build from the repository root):
#   /            landing pages (landing/)
#   /app/        operator UI (frontend/, built for /app/)
#   /api/        backend API, including the realtime WebSocket
#   /media/      MediaMTX (WebRTC/WHEP)
#   /live/       ML node: live boxes and model switches
#
#   docker build -f gateway/Dockerfile -t crimetor-gateway .
#
# Written for the classic builder too (no BuildKit-only syntax).

FROM node:24-alpine AS frontend

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build


FROM nginx:1.29-alpine

# Upstreams, resolved per request through RESOLVER (Docker's DNS), so a
# recreated container with a new address is found, and the gateway starts
# even while an upstream is down.
ENV API_UPSTREAM=http://api:8000 \
    MEDIA_UPSTREAM=http://mediamtx:8889 \
    ML_UPSTREAM=http://ml:8090 \
    RESOLVER=127.0.0.11 \
    NGINX_ENVSUBST_FILTER=^(API_UPSTREAM|MEDIA_UPSTREAM|ML_UPSTREAM|RESOLVER)$

# Only page files of the landing: never its notes (BILLING.md).
COPY landing/*.html landing/*.css landing/*.js /usr/share/nginx/html/
COPY --from=frontend /frontend/dist /usr/share/nginx/html/app
COPY gateway/nginx/default.conf.template /etc/nginx/templates/default.conf.template

EXPOSE 8080
