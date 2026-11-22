from pathlib import Path

BENCHMARK_PATH = Path("data/benchmarks/cuad.json")
CORPUS_ROOT = Path("data/corpus")

MAX_DOCUMENTS = 10
NUM_QUERIES = 80

LOG_LEVEL = "INFO"                  
LOG_TO_FILE = True                  
LOG_DIR = Path("logs")
MAX_CONSECUTIVE_QUERY_FAILURES = 5  

USE_FIXED_DOCUMENT_SUBSET = True
FIXED_DOCUMENT_SUBDIR = "cuad"

CHUNKING_SCHEME = "structure" 
FIXED_CHUNK_SIZE = 500
FIXED_CHUNK_OVERLAP = 100
STRUCTURE_MAX_CHUNK_SIZE = 800
STRUCTURE_CHUNK_OVERLAP = 100

TOP_K = 4
MIN_HIT_OVERLAP_FRAC = 0.5

USE_CHROMA = True                 
CHROMA_DIR = Path("chroma_db")    
CHROMA_REBUILD = False            
CHROMA_ADD_BATCH = 500            

METADATA_RETRIEVAL_ENABLED = True
METADATA_QUERY_SEPARATOR = ";"

METADATA_METHOD = "bm25"
METADATA_TOP_DOCS = 3          
METADATA_MIN_SCORE_RATIO = 0.5 
                               
METADATA_HEADER_CHARS = 1500   
METADATA_FILENAME_WEIGHT = 3   

MODELS = [
    {"provider": "voyage", "name": "voyage-4-large"},
    # {"provider": "cohere", "name": "embed-v4.0"},
    # {"provider": "local", "name": "BAAI/bge-large-en-v1.5"},
]

ANSWER_PREVIEW_CHARS = 100 

RERANK_ENABLED = True
RERANK_PROVIDER = "voyage"            
RERANK_MODEL = "rerank-2.5"           
RERANK_CANDIDATE_POOL = 24           
RERANK_MAX_CHARS_PER_CHUNK = 650    
