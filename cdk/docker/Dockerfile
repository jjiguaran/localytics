FROM python:3.11-slim

# Churn-prediction SageMaker Processing image.
#
# DEPENDENCIES ONLY: the pipeline code itself (cdk/src/*.py) is packaged fresh
# on every job launch by src/run_sagemaker_job.py, so Python-code changes do
# NOT require rebuilding this image -- only changes to requirements.txt here.
# Rebuild + push with scripts/build_and_push.sh.

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

WORKDIR /opt/ml/processing
CMD ["python3", "sagemaker_processing.py"]