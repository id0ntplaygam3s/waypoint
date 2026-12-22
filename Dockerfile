# Waypoint - predictive LLM load balancer.
# Target runtime: python:3.12 (the wp package avoids 3.13+ syntax on purpose).
FROM python:3.12-slim

# curl is only for the container healthcheck; keep the image lean.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 waypoint

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# wp/ includes the (optional) dashboard assets when they exist; the / route
# degrades gracefully to a 404 until the dashboard is built.
COPY wp/ wp/

# /data holds config + learned stats. Make it writable by the runtime user so
# a fresh named volume (initialised from the image's permissions) works.
RUN mkdir -p /data && chown 10001:10001 /data

USER waypoint
# config + learned-stats db live on the mounted volume, never in the image
VOLUME ["/data"]
EXPOSE 4010

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
  CMD curl -fsS http://127.0.0.1:4010/_status || exit 1

CMD ["python", "-m", "wp", "/data/config.json", "--db", "/data/waypoint.db"]