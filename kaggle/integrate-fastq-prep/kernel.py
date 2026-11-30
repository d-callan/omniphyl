"""Prep kernel: download + cap the INTEGRATE benchmark FASTQs.

CPU-only (no GPU needed). For each run in truth.tsv, downloads both
mates from ENA and writes a deterministic first-CAP_PAIRS-pairs cap
to /kaggle/working/fastq/{run}_{1,2}.cap.fastq.gz.

The screen-bench kernel mounts this kernel's output via
kernel_sources and uses the capped FASTQs directly -- no per-version
re-download (~25 GB of raw reads -> ~5 GB of capped reads, fetched
once).
"""
import csv
import socket
import subprocess
import sys
import time
from pathlib import Path

for host in ("github.com", "ftp.sra.ebi.ac.uk"):
    try:
        socket.create_connection((host, 443), timeout=10)
    except OSError:
        raise SystemExit(
            "NO INTERNET on this kernel VM -- verify phone number at "
            "kaggle.com/settings (required for internet), then re-push.")

WORK = Path("/kaggle/working")
REPO = "https://github.com/d-callan/omniphyl.git"
subprocess.run(["git", "clone", "--depth", "1", REPO,
                str(WORK / "omniphyl")], check=True)
TRUTH = WORK / "omniphyl/kaggle/integrate-screen-bench/truth.tsv"

CAP_PAIRS = 3_000_000
# keep in sync with integrate-screen-bench/kernel.py CAP_OVERRIDES --
# effective per-run cap becomes {run}_{mate}.cap{tag}.fastq.gz
CAP_OVERRIDES = {"ERR11474981": 10_000_000}
FQ = WORK / "fastq"
FQ.mkdir(exist_ok=True)


def dl(url: str, dest: Path, tries: int = 5) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    part = Path(str(dest) + ".part")
    for t in range(tries):
        try:
            subprocess.run(["curl", "-fSL", "--retry", "3",
                            "--retry-all-errors", "-o", str(part),
                            f"https://{url}"], check=True)
            part.replace(dest)
            return
        except subprocess.CalledProcessError:
            part.unlink(missing_ok=True)
            if t == tries - 1:
                raise
            print(f"   dl {url} attempt {t + 1} failed; retrying",
                  flush=True)
            time.sleep(30)


for t in csv.DictReader(open(TRUTH), delimiter="\t"):
    run = t["run_accession"]
    u1, u2 = t["fastq_ftp"].split(";")
    print(f"== {run}", flush=True)
    cap_n = CAP_OVERRIDES.get(run, CAP_PAIRS)
    tag = "" if cap_n == CAP_PAIRS else f"_{cap_n or 'all'}"
    for mate, u in (("1", u1), ("2", u2)):
        cap = FQ / f"{run}_{mate}.cap{tag}.fastq.gz"
        if cap.exists() and cap.stat().st_size:
            continue
        tmp = FQ / f"{run}_{mate}.fastq.gz"
        dl(u, tmp)
        subprocess.run(
            f"zcat {tmp} | head -n {cap_n * 4} | gzip -1 > {cap}",
            shell=True, check=True)
        tmp.unlink()
    print(f"   capped {run} -> {cap.stat().st_size:,} B", flush=True)
print("done")
