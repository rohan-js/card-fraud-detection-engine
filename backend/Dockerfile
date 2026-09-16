FROM python:3.12-slim

WORKDIR /app

# Build tooling for wheels that lack manylinux binaries (kept minimal).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train the model into the image if no dataset is mounted; the app also
# self-trains on first boot, but doing it here keeps startup fast and honest.
RUN python -m app.scripts.train_model

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
