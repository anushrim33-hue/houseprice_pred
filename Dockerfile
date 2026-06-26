# PriceWise — Dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install system deps needed by matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    libfreetype6 \
    libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV FLASK_APP=app.py
ENV FLASK_RUN_HOST=0.0.0.0
ENV PORT=5000

EXPOSE 5000

# Use gunicorn for production-style serving instead of Flask's dev server
CMD ["gunicorn", "-b", "0.0.0.0:5000", "app:app"]
