FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY tests ./tests
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 GIT_PYTHON_REFRESH=quiet
EXPOSE 8000
CMD ["uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]
