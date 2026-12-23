FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Modèle téléchargé pendant le build : pas besoin d'Internet pendant la démo.
# Pour un autre modèle : docker build --build-arg WHISPER_MODEL=small ...
ENV MODEL_DIR=/models
ARG WHISPER_MODEL=base
ENV WHISPER_MODEL=${WHISPER_MODEL}
RUN python -c "import os; from faster_whisper import WhisperModel; WhisperModel(os.environ['WHISPER_MODEL'], device='cpu', compute_type='int8', download_root='/models')"

COPY worker.py .
CMD ["python", "worker.py"]
