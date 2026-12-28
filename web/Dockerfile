# syntax=docker/dockerfile:1

FROM node:26-slim AS base
ENV NEXT_TELEMETRY_DISABLED=1

FROM base AS deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts

FROM base AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .
# Public PostHog ingest key, baked at build (NEXT_PUBLIC_* are inlined by next build).
# Empty by default = analytics off; CI supplies it via --build-arg NEXT_PUBLIC_POSTHOG_KEY=... to enable.
ARG NEXT_PUBLIC_POSTHOG_KEY=
ARG NEXT_PUBLIC_POSTHOG_HOST=https://eu.i.posthog.com
ARG NEXT_DEPLOYMENT_ID=
ENV NEXT_PUBLIC_POSTHOG_KEY=$NEXT_PUBLIC_POSTHOG_KEY
ENV NEXT_PUBLIC_POSTHOG_HOST=$NEXT_PUBLIC_POSTHOG_HOST
ENV NEXT_DEPLOYMENT_ID=$NEXT_DEPLOYMENT_ID
RUN API_BASE_URL="http://localhost:8880" \
  AUTH_GOOGLE_ID="build-time-google-client-id" \
  AUTH_GOOGLE_SECRET="build-time-google-client-secret" \
  AUTH_MICROSOFT_ENTRA_ID_ID="" \
  AUTH_MICROSOFT_ENTRA_ID_ISSUER="" \
  AUTH_MICROSOFT_ENTRA_ID_SECRET="" \
  AUTH_SECRET="build-time-auth-secret" \
  AUTH_URL="http://localhost:3000" \
  CHAT_API_KEY="build-time-placeholder" \
  RESUMABLE_STREAM_REDIS_URL="redis://localhost:6379" \
  npm run build

FROM base AS runner
WORKDIR /app
ENV NODE_ENV=production
ENV PORT=3000
ENV HOSTNAME="0.0.0.0"
RUN groupadd --system --gid 1001 nodejs \
  && useradd --system --uid 1001 --gid nodejs nextjs
COPY --from=builder /app/public ./public
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static
USER nextjs
EXPOSE 3000
# A static file, so the web app stays healthy while the API is down.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD ["node", "-e", "fetch('http://127.0.0.1:' + process.env.PORT + '/favicon.ico').then((r) => process.exit(r.ok ? 0 : 1), () => process.exit(1))"]
CMD ["node", "server.js"]
