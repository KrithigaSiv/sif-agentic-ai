# base image
FROM python:3.11-slim

# workdir
WORKDIR /app

# install dependencies first (cached unless requirements.txt changes)
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# download the embedding model with retries; fail the build if all attempts fail
RUN for i in 1 2 3 4 5 6; do \
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" && exit 0; \
      echo "Attempt $i failed, retrying in 20s..."; \
      sleep 20; \
    done; exit 1

# copy the project
COPY . /app

# build the OSHA/SOP vector store at build time (also downloads the embedding model)
RUN python scripts/build_vector_store.py

# port
EXPOSE 8080

# commands: seed the database (safe to repeat), then start the dashboard
CMD ["sh", "-c", "python scripts/seed_db.py && streamlit run dashboard/streamlit_app.py --server.port=8080 --server.address=0.0.0.0 --server.headless=true"]