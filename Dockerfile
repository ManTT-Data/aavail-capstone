FROM python:3.11-slim

LABEL maintainer="ManTT-Data" \
      description="AAVAIL Revenue Forecasting – IBM AI Enterprise Workflow Capstone"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Install Python dependencies first for layer caching
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy source code, datasets, pre-trained models, and unit tests
COPY . /app

RUN mkdir -p /app/models /app/logs /app/reports

EXPOSE 8080

# Production WSGI server serving Flask app on port 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--timeout", "180", "app:app"]
