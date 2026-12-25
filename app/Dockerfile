FROM python:3.11-slim-bookworm
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES="" \
    PATH="/opt/vox/.venv/bin:$PATH" VOX_HOME=/data/vox
WORKDIR /opt/vox
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgomp1 libsndfile1 libportaudio2 libespeak-ng1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.13.13
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable --no-cache
EXPOSE 10200
ENTRYPOINT ["threepio"]
CMD ["ha"]
