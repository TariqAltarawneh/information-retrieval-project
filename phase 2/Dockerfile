FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False HOST=0.0.0.0

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# builds the features, trains the ranker, evaluates it and writes the report into the image
RUN python run_phase2.py

EXPOSE 7860
CMD ["python", "app.py"]
