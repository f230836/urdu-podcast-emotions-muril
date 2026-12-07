FROM python:3.11-slim

# Hugging Face Spaces runs the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Bake the text encoder into the image so the first visitor doesn't wait for a 1 GB download
RUN python -c "from transformers import AutoTokenizer, AutoModel; \
m='google/muril-base-cased'; AutoTokenizer.from_pretrained(m); AutoModel.from_pretrained(m)"

COPY --chown=user . .

EXPOSE 7860
# XSRF protection must be off for file uploads to work inside the Spaces iframe
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false"]
