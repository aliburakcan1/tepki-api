# Tepki service

Use Python 3.13 and install `requirements.txt` and `requirements-dev.txt`.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the offline suite.
Copy `.env.example` to `.env` and fill credentials locally. Never commit `.env`.
`docker compose up --build` runs the dev API with catalog writers disabled.

## Tag-cloud suggestions

`POST /api/suggestions` returns up to two recent, nonempty distinct values per
category, cached for five minutes. Each category uses the startup-created
`annotation_updated_at` index; an empty category does not transfer the full
annotation catalog to the API process.

## Visitor rate limits

The limiter is a process-local sliding window, not Redis. Inactive visitor
buckets are reclaimed. DigitalOcean showed **one service instance** on
2026-11-29; the repository's `python run.py` command starts one Uvicorn process.
Verify that the deployment has no run-command override and remains one process
before relying on this topology. Multiple replicas or worker processes require
a shared limiter store before scaling; local Compose deliberately has no Redis.
Restarts and rolling-deployment overlap can reset or temporarily multiply quotas.

The service ignores client-chosen session IDs for rate limiting. For ordinary
web requests it accepts an IP signed by the web server with HMAC-SHA256. The
signature covers `v1`, the exact IP and a Unix timestamp separated by newlines,
and expires after 60 seconds. Invalid signatures, invalid IPs and expired/future
timestamps fall back to the peer address after trusted ingress processing.
429 responses include `Retry-After`.

### Coordinated rollout (not performed by a code merge)

1. Verify the web ingress replaces/appends the real address in
   `X-Forwarded-For`. Determine its exact trusted hop count; do not count
   caller-supplied hops. Do not expose the web origin around that ingress.
2. Provision the same random secret of at least 32 characters as service
   `VISITOR_IDENTITY_SECRET` and web **server-only** `BACKEND_VISITOR_SECRET`.
   Never use a `NEXT_PUBLIC_` variable or put the value in an issue or report.
3. Set web `BACKEND_TRUSTED_PROXY_HOPS` to the verified count (1-10).
   The web recomputes signed headers and never forwards caller-supplied signatures.
4. Keep service `FORWARDED_ALLOW_IPS` restricted to its own verified ingress.
   The authenticated visitor header does not require trusting arbitrary web
   egress addresses or setting `FORWARDED_ALLOW_IPS=*`.
5. Deploy service support before enabling web signing. With no secret,
   behavior remains peer-based. Cached background requests without a visitor
   remain bounded by their server peer quota.
6. Verify separate visitor quotas using controlled dev tests, not a deliberate
   live rate-limit flood. Record a comparable New Relic 429/transaction ratio
   before and after rollout. No post-rollout measurement is claimed here.
