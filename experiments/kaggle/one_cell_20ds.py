# ============================================================================
# ONE KAGGLE CELL: 20-dataset local LLM hold-out (Qwen2.5-1.5B, CPU) +
# official Deequ suggestions + bundle of results.
# Settings: Internet ON, CPU notebook (4 vCPU). Run once; takes several hours.
# ============================================================================
import os, sys, subprocess, hashlib, shutil, time, urllib.request

T0 = time.time()
def sh(cmd, **kw):
    print(">>", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)

# 1. Code (public repo; includes the PMLB CSVs)
os.chdir("/kaggle/working")
if not os.path.isdir("/kaggle/working/verdict"):
    sh("git clone -q --depth 1 https://github.com/waqi786/verdict /kaggle/working/verdict")
os.chdir("/kaggle/working/verdict")
sys.path.insert(0, "/kaggle/working/verdict")

# 2. Java for Spark, Python packages
sh("java -version || (apt-get update -qq && apt-get install -y -qq openjdk-17-jdk-headless)")
sh(f"{sys.executable} -m pip install -q pyspark==3.5.1 pydeequ==1.4.0")
sh(f"{sys.executable} -m pip install -q llama-cpp-python")

# 3. Model: Qwen2.5-1.5B-Instruct Q4_K_M, check SHA-256 against the paper
GGUF = "/kaggle/working/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
EXPECTED = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
os.makedirs("/kaggle/working/models", exist_ok=True)
if not os.path.exists(GGUF):
    sh(f"curl -L -o {GGUF} https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf")
h = hashlib.sha256(open(GGUF, "rb").read()).hexdigest()
assert h == EXPECTED, f"SHA-256 mismatch: {h}"
print("model OK", flush=True)

# 4. Local LLM hold-out on the 20 datasets (same samples and errors as the hold-out)
from experiments.holdout_is_nocorr import V3_DATASETS
os.makedirs("/kaggle/working/verdict/results", exist_ok=True)
ds = " ".join(V3_DATASETS)
sh(f"{sys.executable} experiments/llm_local_holdout.py --model {GGUF} --seeds 2 --sizes 50 100 300 "
   f"--datasets {ds} --threads 4 --out /kaggle/working/verdict/results/llm_local_runs_v3_1p5b.csv")
print("LLM done after", round((time.time() - T0) / 60), "min", flush=True)

# 5. Official Deequ suggestions on the same samples (2 seeds to fit the notebook time limit)
os.environ["DEEQU_SEEDS"] = "2"
sh(f"{sys.executable} experiments/hpc/deequ_official_export.py")

# 6. Bundle the results for download
shutil.make_archive("/kaggle/working/verdict_20ds_results", "zip", "/kaggle/working/verdict/results")
print("ALL DONE in", round((time.time() - T0) / 60), "min. Download /kaggle/working/verdict_20ds_results.zip", flush=True)
