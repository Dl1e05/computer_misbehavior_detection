FROM node:24-alpine AS dependencies

WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci

FROM dependencies AS build

COPY . .
RUN npm run build

FROM nginx:1.29-alpine AS production

ENV API_UPSTREAM=http://host.docker.internal:8000 \
    MEDIA_UPSTREAM=http://mediamtx:8889 \
    LIVE_UPSTREAM=http://host.docker.internal:8090 \
    NGINX_ENVSUBST_FILTER=^(API_UPSTREAM|MEDIA_UPSTREAM|LIVE_UPSTREAM)$

COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx/default.conf.template /etc/nginx/templates/default.conf.template

EXPOSE 8080
