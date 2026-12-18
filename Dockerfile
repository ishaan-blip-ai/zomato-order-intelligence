# Slim CPU image for the Zomato Order Intelligence API.
FROM python:3.12-slim

# PYTHONPATH so `import src`, `import app`, `import guardrails`, `import mlops` resolve.
ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# XGBoost Linux wheels bundle OpenMP, so libgomp1 is usually unnecessary.
# Uncomment the next line only if importing xgboost fails inside the image.
# RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Install dependencies first so this layer is cached across code changes.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the application code and the artefacts it loads at start-up.
COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
