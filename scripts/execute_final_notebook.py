"""execute_final_notebook.py — Executa jordan-correa_tommy-rodriguez.ipynb fim-a-fim no Colab L4."""
import subprocess, time

t0 = time.time()
cmd = [
    "jupyter", "nbconvert",
    "--to", "notebook",
    "--execute",
    "--inplace",
    "--ExecutePreprocessor.timeout=3600",
    "/content/jordan-correa_tommy-rodriguez.ipynb",
]
print(">>>", " ".join(cmd), flush=True)
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
ret = p.wait()
print(f"\nNotebook execution finished with code={ret} in {(time.time()-t0)/60:.2f} min", flush=True)
if ret != 0:
    raise RuntimeError(f"nbconvert failed with code {ret}")
