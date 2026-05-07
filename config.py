import os

# raiz do projeto
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")

OUTPUTS = os.path.join(BASE_DIR, "outputs")