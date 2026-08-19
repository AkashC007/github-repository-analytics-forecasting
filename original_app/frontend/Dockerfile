FROM node:20-alpine

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY public ./public
COPY src ./src

ENV HOST=0.0.0.0 \
    PORT=3000 \
    API_PROXY_TARGET=http://api-service:5000

EXPOSE 3000
CMD ["npm", "start"]
