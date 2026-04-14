FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY henry_hub_forecast.py .

ENV EIA_API_KEY=""

CMD ["python", "henry_hub_forecast.py"]