FROM node:22-alpine AS build

WORKDIR /app
COPY package.json package-lock.json* ./
RUN npm install
COPY . .
# Empty base -> same-origin relative requests, proxied to backend by nginx.
ENV VITE_API_BASE_URL=
RUN npm run build

FROM nginx:1.27-alpine AS runtime
COPY --from=build /app/dist /usr/share/nginx/html
# SPA fallback so client-side routing works; proxy /api to the backend via
# an env-driven upstream is left to compose's network (see nginx.conf below).
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
