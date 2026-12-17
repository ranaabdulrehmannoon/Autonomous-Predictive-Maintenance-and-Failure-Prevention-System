# Local notification sink for testing: records Telegram and e-mail messages
# instead of sending them. Standard library only; no packages are installed.
FROM python:3.11-slim

RUN useradd --system --uid 10001 --no-create-home sink
COPY sink.py /app/sink.py
USER sink
EXPOSE 8025 1025
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8025/_health', timeout=2)"
CMD ["python", "-u", "/app/sink.py"]
