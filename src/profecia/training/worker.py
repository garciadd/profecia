"""Un proceso independiente por ajuste; usa el mismo Python que el notebook."""
import json
import sys
from .workflow import execute_job

if __name__ == "__main__":
    execute_job(json.loads(open(sys.argv[1]).read()))
