FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only torch/torchvision first (the default PyPI wheels pull the full CUDA toolkit,
# ballooning the image by several GB) -- this API only ever does CPU inference.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir -e .

COPY models/ models/

EXPOSE 8000

ENV PYTHONUNBUFFERED=1
# PyTorch's OpenMP/MKL thread pool can over-subscribe and segfault under Docker's CPU cgroup
# limits; pin to single-threaded CPU inference, which is also what a single-image API request
# actually needs.
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "src"]
