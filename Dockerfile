# base image
FROM python:3.11-slim

# workdir
WORKDIR /app

# install dependencies first (cached unless requirements.txt changes)
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# copy the project
COPY . /app

# build the OSHA/SOP vector store at build time (also downloads the embedding model)
RUN python scripts/build_vector_store.py

# port
EXPOSE 8080

# commands: seed the database (safe to repeat), then start the dashboard
CMD ["sh", "-c", "python scripts/seed_db.py && streamlit run dashboard/streamlit_app.py --server.port=8080 --server.address=0.0.0.0 --server.headless=true"]