import os
import sys
import yaml
import time
import logging
import pickle
import hashlib
import sqlite3
from queue import Queue
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# Core Luigi Engineering Core
import luigi

# Data Ingestion Stacks
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from transformers import AutoTokenizer

# Database and Embeddings Stacks
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Set up clean execution logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

# =====================================================================
# CONFIGURATION & INITIALIZATION ENGINE
# =====================================================================
CONFIG_YAML = "/data_pipeline/conf/config.yaml"

def bootstrap_and_load_config():
    
    with open(CONFIG_YAML, "r") as f:
        config = yaml.safe_load(f)
        
    for key, path in config["paths"].items():
        if isinstance(path, str):
            config["paths"][key] = os.path.expanduser(path)
            
    os.makedirs(config["paths"]["INCOMING_DIR"], exist_ok=True)
    os.makedirs(config["paths"]["PROCESSED_DIR"], exist_ok=True)
    os.makedirs(config["paths"]["CACHE_DIR"], exist_ok=True)
    
    return config

config = bootstrap_and_load_config()
INCOMING_DIR = config["paths"]["INCOMING_DIR"]
PROCESSED_DIR = config["paths"]["PROCESSED_DIR"]
CACHE_DIR = config["paths"]["CACHE_DIR"]
CHROMA_HOST = config["paths"]["CHROMA_HOST"]
EMBED_MODEL_NAME = config["model_path"]["EMBED_MODEL_NAME"]
BM25_INDEX_PATH = os.path.join(CACHE_DIR, "bm25_index.pkl")
MANIFEST_DB_PATH = os.path.join(CACHE_DIR, "ingestion_manifest.db")
BATCH_SIZE = config["model_path"]["batch_size"]

task_queue = Queue()

# =====================================================================
# CRASH RECOVERY & DE-DUPLICATION ENGINE (SQLITE MANIFEST)
# =====================================================================
def init_manifest_db():
    """Initializes a local state table for absolute transactional guarantees."""
    conn = sqlite3.connect(MANIFEST_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS file_manifest (
            file_hash TEXT PRIMARY KEY,
            file_name TEXT,
            status TEXT,
            updated_at REAL
        )
    """)
    conn.commit()
    conn.close()

def calculate_file_hash(filepath):
    """Generates a SHA-256 fingerprint of file content to detect duplicate text."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()

def get_file_state(file_hash):
    conn = sqlite3.connect(MANIFEST_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT status, file_name FROM file_manifest WHERE file_hash = ?", (file_hash,))
    row = cursor.fetchone()
    conn.close()
    return row if row else (None, None)

def set_file_state(file_hash, file_name, status):
    conn = sqlite3.connect(MANIFEST_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO file_manifest (file_hash, file_name, status, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(file_hash) DO UPDATE SET status=?, updated_at=?
    """, (file_hash, file_name, status, time.time(), status, time.time()))
    conn.commit()
    conn.close()

init_manifest_db()

# =====================================================================
# PHASE 1: LUIGI ORCHESTRATION PIPELINE WITH CRASH RECOVERY
# =====================================================================

class DoclingParsingTask(luigi.Task):
    """Parses incoming raw PDFs. Reuses existing cache if recovering from crash."""
    file_name = luigi.Parameter()
    file_hash = luigi.Parameter()

    def requires(self):
        return None

    def output(self):
        # We target by content hash, ensuring cache integrity even if filename varies
        target_path = os.path.join(CACHE_DIR, f"{self.file_hash}.md")
        return luigi.LocalTarget(target_path)

    def run(self):
        input_file_path = os.path.join(INCOMING_DIR, self.file_name)
        logging.info(f"[Task 1] Crash Recovery Check: Compiling structural Markdown for Hash: {self.file_hash}")
        
        converter = DocumentConverter()
        conversion_result = converter.convert(input_file_path)
        markdown_output = conversion_result.document.export_to_markdown()
        
        with self.output().open("w") as out_file:
            out_file.write(markdown_output)

class MarkdownChunkingTask(luigi.Task):
    """Slices text cache streams into bounded token blocks."""
    file_name = luigi.Parameter()
    file_hash = luigi.Parameter()

    def requires(self):
        return DoclingParsingTask(file_name=self.file_name, file_hash=self.file_hash)

    def output(self):
        target_path = os.path.join(CACHE_DIR, f"{self.file_hash}_chunks.pkl")
        return luigi.LocalTarget(target_path)

    def run(self):
        logging.info(f"[Task 2] Splitting markdown using Token bounds for Hash: {self.file_hash}")
        
        input_file_path = os.path.join(INCOMING_DIR, self.file_name)
        converter = DocumentConverter()
        conversion_result = converter.convert(input_file_path)
        
        tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
        chunker = HybridChunker(tokenizer=tokenizer, max_tokens=2048)
        extracted_chunks = list(chunker.chunk(conversion_result.document))
        
        processed_chunks_payload = []
        for index, element in enumerate(extracted_chunks):
            chunk_data = {
                "chunk_id": f"{self.file_hash}_chunk_{index}",
                "text": element.text,
                "metadata": {
                    "source": self.file_name,
                    "file_hash": self.file_hash,
                    "index": index
                }
            }
            processed_chunks_payload.append(chunk_data)
            
        with open(self.output().path, "wb") as out_file:
            pickle.dump(processed_chunks_payload, out_file)

class ChromaAndBM25LoadTask(luigi.Task):
    """Vectorizes with OOM protection, updates indexes, and drops temporary cache paths on success."""
    file_name = luigi.Parameter()
    file_hash = luigi.Parameter()

    def requires(self):
        return MarkdownChunkingTask(file_name=self.file_name, file_hash=self.file_hash)

    def output(self):
        # Tracker file is named after content hash for structural crash recovery tracking
        target_path = os.path.join(CACHE_DIR, f"{self.file_hash}.complete")
        return luigi.LocalTarget(target_path)

    def run(self):
        logging.info(f"[Task 3] Vector Ingestion Sequence initialized for Hash: {self.file_hash}")
        set_file_state(self.file_hash, self.file_name, "PROCESSING")
        
        with open(self.input().path, "rb") as in_file:
            chunks_payload = pickle.load(in_file)
            
        if not chunks_payload:
            logging.warning("[Task 3] Empty payload array found.")
            return

        embedding_model = SentenceTransformer(EMBED_MODEL_NAME)
        chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=8000)
        collection = chroma_client.get_or_create_collection(
            name="ai_thesis_papers", 
            metadata={"hnsw:space": "cosine"}
        )

        raw_texts = [item["text"] for item in chunks_payload]
        ids = [item["chunk_id"] for item in chunks_payload]
        metadatas = [item["metadata"] for item in chunks_payload]

        # VRAM Protection Batching Loop  
        total_chunks = len(chunks_payload)

        for i in range(0, total_chunks, BATCH_SIZE):
            batch_end = min(i + BATCH_SIZE, total_chunks)
            batch_texts = raw_texts[i:batch_end]
            batch_ids = ids[i:batch_end]
            batch_metadatas = metadatas[i:batch_end]

            batch_embeddings = embedding_model.encode(
                batch_texts, 
                prompt="passage: ", 
                show_progress_bar=False
            )

            collection.add(
                embeddings=batch_embeddings.tolist(),
                documents=batch_texts,
                metadatas=batch_metadatas,
                ids=batch_ids
            )
        
        # 2. Update Sparse BM25 Matrix Token Array
        existing_corpus = []
        if os.path.exists(BM25_INDEX_PATH):
            with open(BM25_INDEX_PATH, "rb") as f:
                existing_corpus = pickle.load(f)
                
        for text in raw_texts:
            existing_corpus.append(text.lower().split(" "))
            
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump(existing_corpus, f)

        # 3. Finalize Atomic File System Swap
        src_path = os.path.join(INCOMING_DIR, self.file_name)
        dest_path = os.path.join(PROCESSED_DIR, self.file_name)
        os.rename(src_path, dest_path)
        
        # 4. Write completion flag token to local storage path
        with self.output().open("w") as tracking_handshake:
            tracking_handshake.write(f"Processed: {time.time()}")

        # Update absolute verification ledger state
        set_file_state(self.file_hash, self.file_name, "COMPLETED")
        logging.info(f"[Pipeline Success] Ingestion completed. Launching dynamic cache cleanup...")
        
        # 5. Clean cache files (.md, _chunks.pkl, and .complete)
        self.cleanup_temporary_caches()

    def cleanup_temporary_caches(self):
        """Purges local intermediate artifacts from disk upon successful transaction resolution."""
        md_cache = os.path.join(CACHE_DIR, f"{self.file_hash}.md")
        pkl_cache = os.path.join(CACHE_DIR, f"{self.file_hash}_chunks.pkl")
        complete_marker = self.output().path

        for temporary_file in [md_cache, pkl_cache, complete_marker]:
            try:
                if os.path.exists(temporary_file):
                    os.remove(temporary_file)
                    logging.info(f"[Cleanup Engine] Safely removed temporary file: {os.path.basename(temporary_file)}")
            except Exception as e:
                logging.error(f"[Cleanup Engine] Non-fatal issue dropping tracking path {temporary_file}: {e}")

# =====================================================================
# ASYNCHRONOUS DAEMON MONITOR WORKER (WATCHDOG)
# =====================================================================

class WatchDogMonitor(FileSystemEventHandler):
    def __init__(self):
        super().__init__()
        self.allow_ext = '.pdf'
        
    def has_pdf_eof(self, filepath):
        try:
            if not os.path.exists(filepath):
                return 1
            file_size = os.path.getsize(filepath)
            if file_size < 4:
                return 1
            with open(filepath, "rb") as f:
                seek_offset = min(1024, file_size)
                f.seek(-seek_offset, 2)
                tail = f.read()
            return 0 if b"%%EOF" in tail else 1
        except Exception as err:
            logging.error(f"Error checking structural PDF health parameters: {err}")
            return 1
       
    def on_created(self, event):
        if event.is_directory or not event.src_path.endswith(self.allow_ext):
            return
            
        file_path = event.src_path
        file_name = os.path.basename(file_path)
        logging.info(f"Target folder event detected: {file_name}")
        
        # Prevent premature processing loops during slow network writes
        time.sleep(1)
        if self.has_pdf_eof(file_path) == 1:            
            logging.info(f"{file_name} is structurally incomplete or uploading. Skipping task execution.")
            return
        
        # 1. Content-based De-duplication Check
        file_hash = calculate_file_hash(file_path)
        status, original_name = get_file_state(file_hash)
        
        if status == "COMPLETED":
            logging.warning(f"[De-duplication System] Aborting process. Exact content hash match found in system database.")
            logging.warning(f"Hash: {file_hash} was previously loaded via filename: '{original_name}'. Removing duplicate incoming file.")
            try:
                os.remove(file_path) # Clear duplicate from incoming folder
            except Exception as e:
                logging.error(f"Could not remove duplicate file from incoming folder: {e}")
            return
            
        if status == "PROCESSING":
            logging.warning(f"[Crash Recovery System] Detected crash recovery trace for Hash {file_hash}. Restarting pipeline utilizing existing cache files.")

        logging.info(f"Dispatching Luigi engine graph for file: {file_name} (Hash: {file_hash})")
        
        # 2. Fire Luigi execution chain        
        task_queue.put((file_name,file_hash))

# =====================================================================
# SYSTEM APPLICATION ENTRY ROUTINE
# =====================================================================

if __name__ == "__main__":
    logging.info("Starting up Ingestion Monitoring Service with Duplication Defense and Crash Recovery...")
    logging.info(f"Monitoring folder path: {INCOMING_DIR}")
    
    event_handler = WatchDogMonitor()
    observer = Observer()
    observer.schedule(event_handler, path=INCOMING_DIR, recursive=False)
    observer.start()
    
    try:
        while True:
            file_name,file_hash = task_queue.get()
            luigi.build(
                [ChromaAndBM25LoadTask(file_name=file_name, file_hash=file_hash)], 
                local_scheduler=True, 
                workers=1
            )
    except KeyboardInterrupt:
        logging.info("Shutting down directory observer daemon routines...")
        observer.stop()
    observer.join()