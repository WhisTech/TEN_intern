FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
# run as a non-root user (security)
RUN useradd -m app && mkdir -p /app/reports /app/data && chown -R app /app
USER app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
CMD ["python", "-m", "portal", "all"]
