"""omniphyl-integrate-screen-bench — clinical ground-truth screen eval.

Runs `omniphyl screen` on six runs from the INTEGRATE cohort
(PRJEB62473; Cunningham-Oakes et al., Genome Medicine 2025,
doi:10.1186/s13073-025-01478-w) where per-sample diagnostic truth is
known from traditional diagnostics + Luminex xTAG GPP
(supplementary file MOESM10). Sample selection and per-run truth in
kaggle/integrate-screen-bench/truth.tsv:

  ERR11474981  Study_5038 RNA  all-negative control
  ERR11495252  Study_5076 RNA  EAEC+ (Luminex) -> expect E. coli indicator
  ERR11474975  Study_5277 DNA  Campylobacter+ shallow run (586k pairs)
  ERR11494420  Study_4943 DNA  Campylobacter+ deep run (20.4M pairs)
  ERR11503858  Study_6368 DNA  Salmonella+ (culture; Luminex miss)
  ERR11476932  Study_1299 RNA  Norovirus+ only (RNA virus)

Verdicts per run: TP / TIER_MISS / OVERCALL / FN / CLEAN / FP for the
expected taxon (substring match on name/display_name/lineage in
hits.tsv and indicators.tsv), plus extra_hits for any other
strict_pathogen/priority hit (not necessarily FP — truth covers only
the ~15 Luminex + ~8 traditional targets; genuine co-infections and
unmeasured pathogens may appear).

Cap-sweep arm: the shallow run is also re-screened with the old
64-read cluster member cap and its (name, status) hit table is
compared to the default run (CAP_SWEEP_MATCH / CAP_SWEEP_DIFF in
bench_report). CONFIRMED is decided on distinct_bp + n_loci (k-mer
breadth, not unit count), so verdicts must not change with cluster
granularity — this arm is the regression check for that invariant.

Reads are capped at CAP_PAIRS pairs per run before screening. This is
a RUNTIME knob, not memory: cluster_reads_streamed keeps the k-mer
index on disk in 64 hash partitions (v1 OOM'd at 14M pairs when it
was all-in-RAM), clustering is globally exact, so full-depth runs are
safe but slow. Runs are ordered by effective cap (light first) and
bench_report is rewritten after every run, so a 12h timeout still
yields partial results -- v6 was SIGKILL'd at 12h inside
cluster_reads_streamed on the 10M-pair RNA run; that override is
now 5M and the deep run goes last. Set CAP_PAIRS = None for full
depth.

Datasets:
  - daniellecallan/omniphyl-v6-ckpts  (w64_e15_best.pt base model)

Output: /kaggle/working/{bench_report.tsv,bench_report.md,truth.tsv,
        screen/<run>.{hits,indicators,evidence}.tsv,.report.{json,md}}
        (+ <run>_cap64.* for the cap-sweep arm)
"""
import csv
import glob
import json
import os
import shutil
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
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

subprocess.run(["git", "clone", "--depth", "1", REPO,
                str(WORK / "omniphyl")], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-e",
                str(WORK / "omniphyl"), "--quiet"], check=True)


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"missing {pattern} under /kaggle/input; "
                         f"mounted={os.listdir('/kaggle/input')}")
    return hits[0]


MODEL = find_one("w64_e15_best.pt")
TRUTH = next((p for p in (
        WORK / "omniphyl/kaggle/integrate-screen-bench/truth.tsv",
        WORK / "truth.tsv",
        *(Path(x) for x in glob.glob("/kaggle/input/**/truth.tsv",
                                     recursive=True)))
        if p.exists()), None)
if TRUTH is None:
    raise SystemExit("truth.tsv not found")
shutil.copy2(TRUTH, WORK / "truth.tsv")

FQDIR = WORK / "fastq"
OUTDIR = WORK / "screen"
FQDIR.mkdir(exist_ok=True)
OUTDIR.mkdir(exist_ok=True)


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


# runtime cap on read pairs per run (memory is handled upstream by
# --read-block streaming; full depth is just slower). None = no cap.
CAP_PAIRS = 3_000_000

# per-run overrides: the metatranscriptomic run is the OOM-pathology
# case -- screen it deeper than the panel default so the benchmark
# still stresses the deep-coverage edge pass instead of only the
# easy prefix. Mounted prep FASTQs are 3M-pair prefixes, so any cap
# > CAP_PAIRS falls back to download+cap. v6 proved 10M pairs does
# not fit the 12h wall (SIGKILL inside clustering); 5M still stresses
# the deep edge while leaving ~9h after the 3M-capped runs.
CAP_OVERRIDES = {"ERR11474981": 5_000_000}


def cap_fastq(src: Path, dest: Path, max_pairs: int | None = CAP_PAIRS
              ) -> Path:
    """Keep the first max_pairs records (4-line FASTQ; ENA reads are
    standard 4-line). Deterministic prefix subsample."""
    if max_pairs is None:
        return src
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    subprocess.run(
        f"zcat {src} | head -n {max_pairs * 4} | gzip -1 > {dest}",
        shell=True, check=True)
    return dest


def mounted(name: str) -> Path | None:
    """Find `name` under /kaggle/input (e.g. the fastq-prep kernel's
    capped FASTQs mounted via kernel_sources). Kaggle datasets
    decompress .gz uploads and drop the suffix, so try the
    uncompressed variant too -- io._open sniffs magic bytes."""
    for n in dict.fromkeys((name, name.removesuffix(".gz"))):
        hits = sorted(glob.glob(f"/kaggle/input/**/{n}", recursive=True))
        if hits:
            return Path(hits[0])
    return None


def capped_pair(run: str, u1: str, u2: str) -> tuple[Path, Path]:
    """Return capped mate paths for `run`: mounted effective-cap
    output (prep kernel or bench-fastqs dataset) if present, else
    download + local cap at the run's effective cap."""
    cap = CAP_OVERRIDES.get(run, CAP_PAIRS)
    tag = "" if cap == CAP_PAIRS else f"_{cap or 'all'}"
    # prep kernel emits the effective cap per run with the same tag
    # convention -- any cap resolves from mounted data if it exists
    m1, m2 = (mounted(f"{run}_{mate}.cap{tag}.fastq.gz")
              for mate in "12")
    if m1 is not None and m2 is not None:
        return m1, m2
    fq1, fq2 = FQDIR / f"{run}_1.fastq.gz", FQDIR / f"{run}_2.fastq.gz"
    dl(u1, fq1)
    dl(u2, fq2)
    c1 = cap_fastq(fq1, FQDIR / f"{run}_1.cap{tag}.fastq.gz",
                   max_pairs=cap)
    c2 = cap_fastq(fq2, FQDIR / f"{run}_2.cap{tag}.fastq.gz",
                   max_pairs=cap)
    fq1.unlink(missing_ok=True)          # raw mates no longer
    fq2.unlink(missing_ok=True)          # needed -- disk hygiene
    return c1, c2


def drop_local(p: Path) -> None:
    """Remove a working-dir FASTQ copy once finished (mounted
    /kaggle/input files are read-only, so unlink fails silently)."""
    try:
        p.unlink()
    except OSError:
        pass


def run_screen(fq1: Path, fq2: Path, pref: Path,
               extra: list[str] | None = None) -> None:
    if Path(str(pref) + ".report.json").exists():
        return
    subprocess.run(
        ["omniphyl", "screen", "--model", MODEL, str(fq1),
         "--reads2", str(fq2), "--out", str(pref), "--batch-size", "512",
         *(extra or [])],
        check=True)


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def match(rows: list[dict], taxon: str) -> tuple[str, str]:
    """Return (match_level, best_name). species match > genus match."""
    tl = taxon.lower()
    genus = tl.split()[0]
    best = ""
    for h in rows:
        blob = "|".join(str(h.get(c, ""))
                        for c in ("name", "display_name", "lineage")).lower()
        if tl in blob:
            return "species", h.get("name", "")
        if genus in blob:
            best = best or h.get("name", "")
    return ("genus", best) if best else ("none", "")


def write_report() -> None:
    """(Re)write bench_report.{tsv,md} from report_rows -- called after
    every run so a Kaggle 12h timeout still leaves partial results."""
    cols = ["run_accession", "study_id", "library_source",
            "expected_taxon", "expected_table", "verdict", "detail",
            "alert_level", "n_hits", "n_indicators", "extra_hits",
            "notes"]
    with open(WORK / "bench_report.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(report_rows)
    with open(WORK / "bench_report.md", "w") as fh:
        fh.write("# INTEGRATE screen benchmark\n\n"
                 "PRJEB62473 ground truth vs `omniphyl screen` "
                 f"(model={os.path.basename(MODEL)})\n\n"
                 "| run | study | lib | expected | table | verdict | "
                 "alert | detail |\n|---|---|---|---|---|---|---|---|\n")
        for r in report_rows:
            fh.write(f"| {r['run_accession']} | {r['study_id']} | "
                     f"{r['library_source']} | {r['expected_taxon']} | "
                     f"{r['expected_table']} | **{r['verdict']}** | "
                     f"{r['alert_level']} | {r['detail']} |\n")
        fh.write("\nextra_hits in bench_report.tsv are candidate FPs but "
                 "may be genuine co-infections / pathogens outside the "
                 "~15-assay diagnostic panel.\n")


report_rows = []
urls = {}
truth_rows = sorted(
    csv.DictReader(open(TRUTH), delimiter="\t"),
    # light caps first; the deep RNA run goes LAST so a timeout still
    # completes the diagnostic-verdict arms before the stress arm
    key=lambda t: CAP_OVERRIDES.get(t["run_accession"], CAP_PAIRS))
for t in truth_rows:
    run, exp, exp_tab = t["run_accession"], t["expected_taxon"], t["expected_table"]
    u1, u2 = t["fastq_ftp"].split(";")
    urls[run] = (u1, u2)
    t0 = time.monotonic()
    print(f"== {run} ({t['study_id']}, {t['library_source']}, "
          f"expect {exp} in {exp_tab})", flush=True)
    fq1c, fq2c = capped_pair(run, u1, u2)
    pref = OUTDIR / run
    run_screen(fq1c, fq2c, pref)
    drop_local(fq1c)
    drop_local(fq2c)

    hits = read_rows(Path(str(pref) + ".hits.tsv"))
    inds = read_rows(Path(str(pref) + ".indicators.tsv"))
    rep = json.loads(Path(str(pref) + ".report.json").read_text())
    alert = rep.get("alert_level", "")

    verdict, detail = "", ""
    if exp_tab == "none":
        bad = [h["name"] for h in hits
               if h.get("tier") in ("strict_pathogen", "priority")]
        verdict = "FP" if bad else "CLEAN"
        detail = ";".join(bad)
    else:
        lvl, nm = match(hits, exp)
        if lvl != "none":
            hd = next(h for h in hits if h["name"] == nm)
            st = hd["status"]
            verdict = ("OVERCALL" if exp_tab == "indicators"
                       else f"TP_{st}")
            detail = (f"hits:{nm}({lvl},{st},"
                      f"loci={hd.get('n_loci', '?')},"
                      f"dbp={hd.get('distinct_bp', '?')},"
                      f"units={hd.get('n_units', '?')})")
        else:
            lvl, nm = match(inds, exp)
            if lvl != "none":
                verdict = ("TP_INDICATOR" if exp_tab == "indicators"
                           else "TIER_MISS")
                detail = f"indicators:{nm}({lvl})"
            else:
                verdict = "FN" if exp_tab == "hits" else "FN_INDICATOR"
                detail = "not detected"

    extra = [h["name"] for h in hits
             if exp == "none" or exp.lower().split()[0] not in
             "|".join(str(h.get(c, "")) for c in
                      ("name", "display_name", "lineage")).lower()]
    report_rows.append({
        "run_accession": run, "study_id": t["study_id"],
        "library_source": t["library_source"], "expected_taxon": exp,
        "expected_table": exp_tab, "verdict": verdict,
        "detail": detail, "alert_level": alert,
        "n_hits": len(hits), "n_indicators": len(inds),
        "extra_hits": ";".join(extra), "notes": t["notes"]})
    print(f"   -> {verdict} {detail} (alert={alert}) "
          f"[{(time.monotonic() - t0) / 60:.1f} min]", flush=True)
    write_report()

# --- cap-sweep arm ------------------------------------------------
# Re-run the shallowest run with the old 64-read member cap. Verdicts
# are decided on distinct k-mer breadth (n_loci / distinct_bp), so the
# (name, status) hit table must be identical -- any diff means cap
# granularity can still move a call.
SWEEP_RUN = "ERR11474975"
pref_old = OUTDIR / f"{SWEEP_RUN}_cap64"
fq1c, fq2c = capped_pair(SWEEP_RUN, *urls[SWEEP_RUN])
run_screen(fq1c, fq2c, pref_old, extra=["--cluster-max-reads", "64"])
base = {(h["name"], h["status"])
        for h in read_rows(Path(str(OUTDIR / SWEEP_RUN) + ".hits.tsv"))}
old = {(h["name"], h["status"])
       for h in read_rows(Path(str(pref_old) + ".hits.tsv"))}
sweep_diff = sorted(f"{n}({s})" for n, s in base ^ old)
report_rows.append({
    "run_accession": f"{SWEEP_RUN}@cap64", "study_id": "Study_5277",
    "library_source": "DNA", "expected_taxon": "cap-sweep",
    "expected_table": "invariance",
    "verdict": "CAP_SWEEP_DIFF" if sweep_diff else "CAP_SWEEP_MATCH",
    "detail": ";".join(sweep_diff) or "hit table identical",
    "alert_level": "", "n_hits": len(old),
    "n_indicators": "", "extra_hits": "",
    "notes": f"default n_hits={len(base)} vs cap64 n_hits={len(old)}"})
print(f"== cap-sweep {SWEEP_RUN}: "
      f"{'MATCH' if not sweep_diff else 'DIFF ' + str(sweep_diff)}",
      flush=True)
write_report()

print("done -> bench_report.{tsv,md}")
