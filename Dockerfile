FROM python:3.12-slim
WORKDIR /app
COPY . .
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
# 0.0.0.0 so the port is reachable from outside the container (n8n, a web form, etc.)
CMD ["python", "-m", "support", "serve", "--host", "0.0.0.0", "--port", "8000"]
