FROM python:3.11-slim

WORKDIR /app

# Install dependensi sistem minimal untuk Pillow / TensorFlow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY APP.PY .
COPY templates/ templates/
COPY model/ model/

EXPOSE 5000

CMD ["python", "APP.PY"]
