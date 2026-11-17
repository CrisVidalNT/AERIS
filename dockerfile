FROM python:3.13-slim

WORKDIR /app

RUN python -m pip install --no-cache-dir numpy pandas streamlit==1.67.0

COPY app.py ./app.py
COPY models/aeris_cvae_lambda3.npz ./models/

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]