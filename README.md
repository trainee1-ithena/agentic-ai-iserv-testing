# Agentic AI Testing Framework: RAG Pipeline

This repository contains the Proof of Concept (POC) for the RAG (Retrieval-Augmented Generation) pipeline, designed to index a target codebase and retrieve semantically relevant code chunks for automated test generation.

## ⚙️ Prerequisites & Setup

1. **Install Dependencies:**
   Ensure you have installed the required packages using the `requirements.txt` file.
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables (`.env`)**
   Create a `.env` file inside the `poc/` directory. Below is the full breakdown of the required and optional environment variables and what they do.

   | Variable | Description | Default / Example |
   | :--- | :--- | :--- |
   | `GEMINI_API_KEY` | **Required.** Your Google Gemini API key used by the framework to process queries or generate tests. | `your-gemini-api-key-here` |
   | `APP_URL` | **Required.** The base URL where your target frontend/backend application is locally running. | `http://localhost:3000` |
   | `REPO_PATH` | **Required.** The absolute local path to the codebase repository you want to ingest. | `/absolute/path/to/your/repo` |
   | `TEST_USERNAME` | **Required.** A valid testing username to authenticate against the target application. | `your-test-username` |
   | `TEST_PASSWORD` | **Required.** The password for the testing account. | `your-test-password` |
   | `APP_ID` | **Required.** A unique identifier for the repository. Used by the MySQL database to prevent hash collisions between different ingested apps. | `my-app` |
   | `QDRANT_URL` | The URL of your running Qdrant vector database instance. | `http://localhost:6333` |
   | `COLLECTION_NAME` | The namespace inside Qdrant where your code chunks will be stored as vectors. | `app_code` |
   | `DB_HOST` | The hostname for the MySQL database. | `localhost` |
   | `DB_PORT` | The port for the MySQL database. | `3306` |
   | `DB_NAME` | The name of the database used to cache file indexing states and hashes. | `ai_testing_framework` |
   | `DB_USER` | **Required.** The MySQL username. | `aiuser` |
   | `DB_PASSWORD`| **Required.** The MySQL password. | `aipassword` |

3. **External Services:**
   Ensure you have a MySQL instance and a Qdrant instance running and accessible at the host/ports specified in your `.env`.

---

## 📥 Ingestion Pipeline (`ingest.py`)

The ingestion pipeline walks the target repository, generates AST-based chunks, stores file hashes in MySQL (for incremental updates), and embeds the chunks into Qdrant using the `nomic-embed-text-v1.5` model.

### Basic Usage
```bash
python poc/ingest.py
```

### Command-Line Flags
* `--repo PATH` : Overrides the `REPO_PATH` defined in your `.env` file.
* `--dry-run` : Executes the repository walk, hashing, and chunking locally, but **skips** embedding the vectors and writing to Qdrant. Useful for testing the chunker.
* `--debug` : Sets the logging level to `DEBUG`, exposing granular details like tiny skipped chunks and AST boundary detection.
* `--token-max N` : Overrides the default maximum token limit per chunk (default is 800). Setting a higher limit (e.g., 2000) reduces hard truncation on massive files.
* `--collection NAME` : Overrides the Qdrant `COLLECTION_NAME` defined in your `.env` file.

---

## 🔍 Retrieval Pipeline (`retriever.py`)

The retrieval script queries the Qdrant database to find code chunks relevant to a specific testing workflow. It applies semantic searching, metadata boosting, and test-type specific filtering.

### Basic Usage
```bash
python poc/retriever.py "Login -> Create Ticket -> Submit"
```
*Note: You can pass a single string or a multi-step workflow separated by `->`.*

### Command-Line Flags
* `--test-type {playwright,unit}` : Defines the type of test you are generating. 
  * `playwright` (Default): Returns backend logic, frontend components, and explicitly fetches paired UI chunks (`component_ui`).
  * `unit`: Excludes all frontend/UI chunks entirely, focusing strictly on controllers, models, utilities, etc.
* `--top-k N` : The number of Qdrant hits to retrieve **per workflow step** (Default: 8).
* `--max-results N` : The maximum total chunks returned after deduplication and metadata boosting across all steps (Default: 20).

---

## 🛠️ Maintenance & Utility Scripts

### Incremental Sync (`sync.py`)
Re-indexes only files that have been modified, added, or deleted since the last ingestion, saving time and API/compute costs.
```bash
python poc/sync.py [--dry-run] [--repo PATH]
```
* `--dry-run`: Prints which files are new, changed, or deleted without modifying Qdrant or MySQL.

### Patch Missing Embeddings (`patch_embed.py`)
Computes stable point IDs for all chunks in the codebase and asks Qdrant which ones are missing. It then embeds **only** the missing chunks. Safe to run if a previous ingest process crashed midway.
```bash
python poc/patch_embed.py [--dry-run]
```

### Verification (`check_qdrant.py`)
Runs the chunker locally and compares the exact expected chunk count and breakdown by type against the ground-truth data stored live in your Qdrant collection.
```bash
python poc/check_qdrant.py
```
