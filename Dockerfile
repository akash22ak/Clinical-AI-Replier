FROM python:3.12-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_lg

COPY . .

# The UIs override this command in docker-compose.yml
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
