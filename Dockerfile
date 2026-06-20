# APU Demand Forecasting — single container (FastAPI API + static dashboard)
FROM python:3.11-slim

# libgomp1 is required by LightGBM at runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the whole project (bundled data + pre-trained models + frontend)
COPY . .

EXPOSE 8000

# Run from backend/ so the file-relative paths (../src, ../models, ../frontend,
# ../data) resolve correctly. Models are pre-trained and bundled — no training
# happens at container start.
WORKDIR /app/backend
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
