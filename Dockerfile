FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY dhawq dhawq
COPY scripts scripts
COPY static static
COPY data/catalog.json data/item_embeddings.npy data/metrics.json data/
# product photos come from the DummyJSON CDN at build time
RUN python scripts/build_catalog.py --images
ENV DHAWQ_DB_PATH=/data/store.db
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "dhawq.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
