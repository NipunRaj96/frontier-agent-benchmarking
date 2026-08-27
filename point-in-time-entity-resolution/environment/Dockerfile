# The single container image for BOTH the agent run and the verifier (canonical TB2).
# Install every system dependency and package needed here, including pytest for verification.
# Do NOT COPY solution/ or tests/ into this image.

FROM public.ecr.aws/docker/library/python:3.13-slim-bookworm@sha256:01f42367a0a94ad4bc17111776fd66e3500c1d87c15bbd6055b7371d39c124fb

# Install Python dependencies (pinned) — agent tools + verifier deps baked at build time
RUN pip install --no-cache-dir \
        duckdb==1.3.1 \
        polars==1.30.0 \
        pyarrow==20.0.0 \
        pytest==8.4.1 \
        pytest-json-ctrf==0.3.5

# Create output directory pre-emptively (verifier reads artifacts from here)
RUN mkdir -p /app/output /app/input

# Copy input data into the image so the agent can access it
COPY data /app/input

WORKDIR /app
