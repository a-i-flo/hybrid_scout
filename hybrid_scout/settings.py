import os
from dotenv import load_dotenv

load_dotenv()  # load from .env into environment

def require(name: str) -> str:
    value = os.getenv(name)
    if value is None or value == "":
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


FILE_DIR = require("FILE_DIR")
BEDROCK_REGION = require("BEDROCK_REGION")
BEDROCK_MODEL_ID = require("BEDROCK_MODEL_ID")
EMBEDDING_DIM = int(require("EMBEDDING_DIM"))
OPENSEARCH_REGION = require("OPENSEARCH_REGION")
OPENSEARCH_HOST = require("OPENSEARCH_HOST")
INDEX_NAME = require("INDEX_NAME")


CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
