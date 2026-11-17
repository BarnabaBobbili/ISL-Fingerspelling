# Hugging Face Space (Docker SDK) image for the ISL fingerspelling app.
# Build the Space folder first:  python scripts/make_hf_space.py
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgles2 libegl1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    OMP_NUM_THREADS=2 \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements-server.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-server.txt

COPY --chown=user . .

EXPOSE 7860
CMD ["python", "app/server.py", "--host", "0.0.0.0", "--port", "7860"]
