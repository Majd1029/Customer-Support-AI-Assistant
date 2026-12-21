FROM node:20-alpine AS build
WORKDIR /ui
COPY rag-ui/package.json rag-ui/package-lock.json ./
RUN npm ci
COPY rag-ui/ ./
ARG VITE_API_URL
ENV VITE_API_URL=$VITE_API_URL
ARG VITE_SIGN_IN_ONLY
ENV VITE_SIGN_IN_ONLY=$VITE_SIGN_IN_ONLY
ARG VITE_NO_SHARING
ENV VITE_NO_SHARING=$VITE_NO_SHARING
ARG VITE_EMAIL_SIGN_IN
ENV VITE_EMAIL_SIGN_IN=$VITE_EMAIL_SIGN_IN
RUN npm run build

FROM nginx:1.27-alpine
COPY deploy/company-server/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /ui/dist /usr/share/nginx/html
