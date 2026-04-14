import nbformat
from nbclient import NotebookClient
import glob
import sys

for nb_path in glob.glob("*.ipynb"):
    print(f"Executing {nb_path}...")
    try:
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        
        client = NotebookClient(nb, timeout=3600, kernel_name='python3')
        client.execute()
        
        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"Successfully executed and saved {nb_path}")
    except Exception as e:
        print(f"Failed to execute {nb_path}: {e}")
