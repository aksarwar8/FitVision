# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 libportaudio2 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --no-create-home --uid 10001 fitvision \
    && install -d -o fitvision -g fitvision /var/lib/fitvision
WORKDIR /app
COPY pyproject.toml README.md requirements-api.txt requirements-app-windows.txt ./
COPY src ./src
RUN pip install --no-cache-dir . imageio-ffmpeg==0.8.1 scipy==1.17.1
ENV FITVISION_POSE_MODEL=/models/pose_landmarker_lite.task

FROM base AS backend
RUN pip install --no-cache-dir -r requirements-api.txt onnxruntime==1.23.2 && pip check
ENV FITVISION_API_STORAGE=/var/lib/fitvision
USER 10001
EXPOSE 8000
CMD ["python","-m","fitvision.service","--host","0.0.0.0"]

FROM base AS dashboard
RUN pip install --no-cache-dir -r requirements-app-windows.txt httpx==0.28.1 && pip check
COPY streamlit_app.py phase8_dashboard.py api_dashboard.py ./
USER 10001
EXPOSE 8501
CMD ["python","-m","streamlit","run","streamlit_app.py","--server.address","0.0.0.0","--server.headless","true","--server.maxUploadSize","75","--browser.gatherUsageStats","false"]
