FROM node:22-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json* ./
RUN npm ci || npm install

FROM node:22-alpine AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

FROM node:22-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1
RUN addgroup -S myth && adduser -S myth -G myth
COPY --from=builder /app/public ./public
COPY --from=builder --chown=myth:myth /app/.next/standalone ./
COPY --from=builder --chown=myth:myth /app/.next/static ./.next/static
USER myth
EXPOSE 3000
CMD ["node", "server.js"]
