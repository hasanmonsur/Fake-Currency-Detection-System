FROM python:3.12-slim
WORKDIR /app
COPY backend/pyproject.toml ./
COPY backend/src ./src
RUN pip install --no-cache-dir .
COPY backend/alembic.ini ./
COPY backend/migrations ./migrations
COPY backend/data/templates ./data/templates
RUN mkdir -p data/evidence data/models && useradd --uid 10001 --create-home banknote && chown -R banknote:banknote /app
USER banknote
ENV BNAI_API_HOST=0.0.0.0 BNAI_EVIDENCE_DIR=/app/data/evidence BNAI_MODELS_DIR=/app/data/models BNAI_TEMPLATES_DIR=/app/data/templates
ENV BNAI_DATABASE_URL=sqlite:////app/data/banknoteai.db
EXPOSE 8000
CMD ["banknoteai"]
