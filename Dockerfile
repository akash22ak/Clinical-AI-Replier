FROM python:3.12-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_lg

COPY . .

# Not as root: a hole in one of the packages must not own the container.
RUN useradd --create-home clinic && mkdir /state && chown clinic /state
USER clinic

# docker-compose.yml overrides this for the worker and the screens
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
