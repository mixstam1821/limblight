FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src src
COPY dbt dbt
COPY web web
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -e ".[orchestration]"
ENV LIMBLIGHT_DATA=/data DAGSTER_HOME=/data/dagster
VOLUME /data
EXPOSE 3000
CMD ["sh", "-c", "mkdir -p $DAGSTER_HOME && dagster dev -h 0.0.0.0 -p 3000 -m limblight.definitions"]
