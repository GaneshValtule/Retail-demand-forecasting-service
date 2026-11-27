# ---- Build stage ----
FROM node:22-alpine AS build
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY . .
# Live mode: API base baked into the bundle; nginx proxies /api/ to the api service.
# (The static snapshot site is built by CI with VITE_DATA_MODE=static, not by this image.)
ARG VITE_DATA_MODE=live
ARG VITE_API_BASE=/api
ARG VITE_BASE_PATH=/
ENV VITE_DATA_MODE=${VITE_DATA_MODE} VITE_API_BASE=${VITE_API_BASE} VITE_BASE_PATH=${VITE_BASE_PATH}
RUN npm run build

# ---- Runtime stage ----
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
