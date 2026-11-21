FROM python:3.12-slim
WORKDIR /code
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
COPY requirements.txt requirements-transformer.txt constraints-runtime.txt ./
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-transformer.txt -c constraints-runtime.txt
COPY app ./app
COPY src ./src
COPY outputs/model_comparison.json ./outputs/model_comparison.json
COPY models/visobert_context_final/best ./models/visobert_context_final/best
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
