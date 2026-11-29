import yaml, os, logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("churnsense")
def load_config(path="config.yaml"):
    with open(path) as f: return yaml.safe_load(f)
def ensure_dirs():
    for d in ["data/raw","data/processed","models","reports/figures"]:
        os.makedirs(d, exist_ok=True)
