FROM python:3.10-slim

WORKDIR /app

# Install essential operating system dependencies
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# Copy and install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source code into the container
COPY . .

# Orchestrate the pipeline at build-time to generate data and serialize .pkl artifacts
RUN python run_all.py

# Expose the network port required by Hugging Face Spaces
EXPOSE 7860

# Optimized bootstrap command for Hugging Face container deployment
CMD ["streamlit", "run", "src/ui.py", "--server.port=7860", "--server.address=0.0.0.0"]
