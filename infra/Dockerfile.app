# Build from project root:  docker build -f infra/Dockerfile.app -t sketchops-app .
FROM python:3.11-slim
WORKDIR /code
ENV PYTHONUNBUFFERED=1 HF_HOME=/code/.hf
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000 8501
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
