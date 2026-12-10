FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace

COPY backend/recommender_api/requirements.txt /workspace/backend/recommender_api/requirements.txt
RUN pip install --no-cache-dir -r backend/recommender_api/requirements.txt

# Keep the repository paths intact: the service imports the shared production
# scorer from models/group_personal_recommender_v1/production.
COPY backend/recommender_api/app /workspace/backend/recommender_api/app
COPY models/group_personal_recommender_v1/production /workspace/models/group_personal_recommender_v1/production

WORKDIR /workspace/backend/recommender_api

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
