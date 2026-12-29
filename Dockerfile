# CPU image: runs the tests and reproduces every table from the saved count pools.
# docker build -t flood-lulc . && docker run --rm -v $PWD:/app flood-lulc python scripts/reproduce_main_table.py --exp configs/exp_m4_main.yaml
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY src/ src/
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/
CMD ["python", "-m", "pytest", "-q", "tests"]
