# The dashboard alone, as it is hosted: requirements-app.txt and the committed app/data/*.parquet.
# No warehouse, dbt or models.
#   docker build -f Dockerfile.app -t retention-analytics-app .
#   docker run --rm -p 8501:8501 --env-file .env retention-analytics-app
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /project
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

# What the pages import: the app, the AI analyst, the what-if and sample-size functions of
# analysis/ (with the settings they read) and pipelines/config.py.
COPY .streamlit/config.toml .streamlit/config.toml
COPY config/ config/
COPY pipelines/ pipelines/
COPY analysis/ analysis/
COPY ai_analyst/ ai_analyst/
COPY app/ app/

RUN useradd --create-home --uid 1000 analyst && chown -R analyst /project
USER analyst

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
