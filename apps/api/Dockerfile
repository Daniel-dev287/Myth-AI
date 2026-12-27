FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends gcc libmariadb3 libmariadb-dev bubblewrap \
    libpango-1.0-0 libpangoft2-1.0-0 libgdk-pixbuf-2.0-0 libcairo2 libffi8 fonts-dejavu-core shared-mime-info \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 mythuser
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p /app/journals /app/workspace /app/data /app/artifacts /app/reports && chown -R mythuser:mythuser /app
USER mythuser
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
