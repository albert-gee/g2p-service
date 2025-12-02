# Stage 1: Builder Stage
##################################
FROM python:3.11-slim AS builder

# Set environment variables: disable .pyc files, unbuffer Python output, make apt-get non-interactive
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Download and compile all the dependencies into ready-to-use binary files (.whl) stored in the /wheels folder.
# This allows the final image to install them instantly without needing heavy compilers or re-downloading them.
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip wheel --wheel-dir /wheels -r /app/requirements.txt

# Install dependencies from the pre-compiled wheels for download_model.py
RUN python -m pip install --no-index --find-links=/wheels -r /app/requirements.txt

# Copy and run the model download script to fetch pretrained models
COPY src/download_model.py /app/download_model.py
RUN python /app/download_model.py

# Stage 2: Runtime Stage
##################################
FROM python:3.11-slim AS runtime

# Set environment variables: disable .pyc files, unbuffer Python output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Create non-root user
RUN groupadd -r app && useradd -r -g app -m -d /home/app -s /sbin/nologin app
WORKDIR /home/app

# Copy pre-compiled wheels from builder stage
COPY --from=builder /wheels /wheels

# Copy requirements file from builder stage
COPY --from=builder /app/requirements.txt /tmp/requirements.txt

# Install dependencies from the pre-compiled wheels and clean up
RUN python -m pip install --no-index --find-links=/wheels --no-cache-dir -r /tmp/requirements.txt && \
    rm -rf /wheels /tmp/requirements.txt

# Copy application source code
COPY --chown=app:app . /home/app/
# Remove the model download script and requirements file as they are no longer needed
RUN rm -f /home/app/src/download_model.py /home/app/src/requirements.txt

# Copy pretrained models from builder stage
COPY --from=builder --chown=app:app /app/pretrained_models /home/app/src/pretrained_models

USER app
WORKDIR /home/app/src

EXPOSE 8000

CMD ["gunicorn", "main:app", "--workers", "1", "--worker-class", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000", "--timeout", "120", "--access-logfile", "-"]
