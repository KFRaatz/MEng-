# Patch for the extension of December 2026 (small deep networks, RQ7; every learned distribution in RQ2: rq2x;
# fast and small networks under disturbances: rq5x; the pilot study of the extension). Run it in a notebook cell on
# SageMaker after uploading mcts_jssp_code_full_01dec.zip anywhere under /home/sagemaker-user.
#   * it stops if anything is still running;
#   * it backs up ~/mcts_jssp first;
#   * it replaces only the changed files and adds the new ones: networks, results, logs, artifacts and your
#     notebook are not touched; study.yaml only gets the new steps (your settings stay as they are);
#   * it checks that every finished experiment still finds its results folder, lists what the extension needs,
#     and runs the quick tests.
# Then open sagemaker_extension.ipynb and run X0 (setup) and X1 (pilot study).
import glob, hashlib, json, os, py_compile, re, shutil, subprocess, sys, time, zipfile
HOME = "/home/sagemaker-user"
DST = f"{HOME}/mcts_jssp"
MARKER = "mcts_jssp/configs/extension.yaml"
FILES = [
    "README.md", "run_pipeline.py", "sagemaker_extension.ipynb",
    "configs/extension.yaml", "configs/pilot_extension.yaml",
    "configs/experiments/rq2x.yaml", "configs/experiments/rq5x.yaml",
    "src/mctsjssp/cli.py",
    "src/mctsjssp/analysis/disturbed_report.py", "src/mctsjssp/analysis/report.py", "src/mctsjssp/analysis/rq.py",
    "src/mctsjssp/analysis/training_report.py",
    "src/mctsjssp/experiments/artifacts.py", "src/mctsjssp/experiments/design.py", "src/mctsjssp/experiments/pilot.py",
    "src/mctsjssp/training/robustness.py", "src/mctsjssp/training/self_label.py", "src/mctsjssp/training/trainer.py",
    "tests/test_experiments.py", "tests/test_extension.py",
]
BEFORE = {"README.md": "96748b02b062",
          "run_pipeline.py": "ed8e7f62fa8b",
          "src/mctsjssp/cli.py": "f18f29336bb7",
          "src/mctsjssp/analysis/disturbed_report.py": "380b7e825c58",
          "src/mctsjssp/analysis/report.py": "2eee51705a27",
          "src/mctsjssp/analysis/rq.py": "38503d021e37",
          "src/mctsjssp/analysis/training_report.py": "09cc7cf0de60",
          "src/mctsjssp/experiments/artifacts.py": "aaa820ebb682",
          "src/mctsjssp/experiments/design.py": "46211683a79a",
          "src/mctsjssp/experiments/pilot.py": "c653ec2a301d",
          "src/mctsjssp/training/robustness.py": "6298230c9a5e",
          "src/mctsjssp/training/self_label.py": "1812bd932753",
          "src/mctsjssp/training/trainer.py": "88783b0a4379",
          "tests/test_experiments.py": "f220b349945a"}   # sha1 (12) of the 27 Nov code that this patch replaces
NEW_STEPS = ["pilot_x", "train_x", "disturbed_x", "rq2x", "rq5x"]
FINISHED = ["rq1", "rq2", "rq3", "rq4", "rq5", "rq6", "fast", "sensitivity_c", "rules"]

# 0. nothing may be running
busy = subprocess.run(["pgrep", "-af", "run_pipeline.py|-m mctsjssp"], capture_output=True, text=True).stdout.strip()
assert not busy, "something is still running - do NOT stop it; run this cell when it has finished:\n" + busy
assert os.path.isdir(DST), f"{DST} not found"

# 1. the new zip, whatever its name
def is_new(path):
    try:
        with zipfile.ZipFile(path) as z:
            return MARKER in z.namelist()
    except (OSError, zipfile.BadZipFile):
        return False
zips = sorted((p for p in glob.glob(f"{HOME}/**/*.zip", recursive=True) if is_new(p)), key=os.path.getmtime)
assert zips, "the new zip is not on SageMaker yet - upload mcts_jssp_code_full_01dec.zip and run this cell again"
ZIP = zips[-1]
print("zip:", ZIP)

# 2. backup first: the whole folder if it fits comfortably on the disk, otherwise everything but results/
def size_of(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
total = size_of(DST)
results = size_of(f"{DST}/results") if os.path.isdir(f"{DST}/results") else 0
free = shutil.disk_usage(HOME).free
backup = f"{HOME}/mcts_jssp_backup_{time.strftime('%Y%m%d_%H%M')}"
if free > 1.2 * total + 2e9:
    shutil.copytree(DST, backup, symlinks=True)
    print(f"backup: {backup} (whole folder, {total / 1e9:.2f} GB)")
else:
    shutil.copytree(DST, backup, symlinks=True, ignore=lambda d, names: ["results"] if d == DST else [])
    print(f"backup: {backup} (everything but results/, {(total - results) / 1e9:.2f} GB; not enough free disk "
          f"for the {results / 1e9:.1f} GB of results, which the patch does not touch)")

# 3. the changed and new files
sha = lambda data: hashlib.sha1(data).hexdigest()[:12]
changed, added = [], []
with zipfile.ZipFile(ZIP) as z:
    for f in FILES:
        data, path = z.read(f"mcts_jssp/{f}"), f"{DST}/{f}"
        if os.path.exists(path):
            old = sha(open(path, "rb").read())
            if f in BEFORE and old != BEFORE[f]:
                print(f"  note: {f} differed from the 27 Nov code (old copy in the backup)")
            changed.append(f)
        else:
            added.append(f)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path + ".new", "wb") as fh:
            fh.write(data)
        os.replace(path + ".new", path)
        assert sha(open(path, "rb").read()) == sha(data)
        if f.endswith(".py"):
            py_compile.compile(path, doraise=True)
print(f"replaced {len(changed)} files, added {len(added)}:")
for f in changed:
    print("  changed:", f)
for f in added:
    print("  new:    ", f)

# 4. study.yaml: only the new steps, after 'rules' (your settings stay as they are)
study_path = f"{DST}/study.yaml"
study = open(study_path, encoding="utf-8").read()
missing = [s for s in NEW_STEPS if not re.search(rf"^\s*- {s}\b", study, re.M)]
if missing:
    m = re.search(r"^(\s*)- rules\b.*\n", study, re.M) or re.search(r"^(\s*)- run\b.*\n", study, re.M)
    if m:
        lines = "".join(f"{m.group(1)}- {s}\n" for s in missing)
        study = study[:m.end()] + lines + study[m.end():]
        open(study_path, "w", encoding="utf-8").write(study)
        print(f"study.yaml: steps {', '.join(missing)} added after '- {m.group(0).split('-', 1)[1].split()[0]}' "
              f"(nothing else changed)")
    else:
        print("study.yaml: no step list found; the notebook names the steps itself, so nothing is needed")

# 5. checks: the finished experiments still find their results; what the extension needs
check = r'''
import importlib.util, json, sys, yaml
from pathlib import Path
sys.path.insert(0, "src")
spec = importlib.util.spec_from_file_location("rp", "run_pipeline.py"); rp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)
study = yaml.safe_load(open("study.yaml"))
runner = rp.Runner(study, dry_run=True)
ok = True
for e in %s:
    d = runner.run_dir(e)
    f = d / "results.jsonl"
    if f.exists():
        done = len({json.loads(l).get("key") for l in open(f) if l.strip()})
        print(f"  {e:14s} {d.name:26s} {done:5d} runs found")
    else:
        others = sorted(p.name for p in d.parent.glob(f"{e}-*"))
        if others:
            ok = False
            print(f"  {e:14s} {d.name:26s} NOT FOUND, but {others} exist <- send me this output")
        else:
            print(f"  {e:14s} {d.name:26s} (no results: not run here)")
print("results folders of the finished experiments: " + ("unchanged" if ok else "CHECK ABOVE"))
models = runner.artifacts_dir() / "models"
need = rp.NEEDED_X
have = [n for n in need if (models / n / "best.pt").exists() and (models / n / "summary.json").exists()]
status = lambda n: "ok" if n in have else ("to train (train_x)" if n.startswith(("slr", "saz")) else "MISSING")
print("networks rq2x needs: " + ", ".join(f"{n} {status(n)}" for n in need))
levels = json.load(open(runner.artifacts_dir() / "entropy_levels.json")) if (runner.artifacts_dir() / "entropy_levels.json").exists() else {}
print("levels chosen so far: " + ", ".join(f"{k} {v['best']:g}" for k, v in sorted(levels.items())))
best = min((v["scores"][str(v["best"])], k) for k, v in levels.items() if k in ("U", "MWKR", "MOR", "SPT", "FIFO") and str(v["best"]) in v["scores"]) if levels else None
print(f"best fixed distribution on the validation instances: {best[1] if best else '?'}")
''' % json.dumps(FINISHED)
res = subprocess.run([sys.executable, "-c", check], cwd=DST, env={**os.environ, "PYTHONPATH": "src"},
                     capture_output=True, text=True)
print("checks:\n" + (res.stdout or "") + (res.stderr[-1500:] if res.returncode else ""))

# 6. quick tests of the new code (about a minute)
res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not slow",
                      "tests/test_extension.py", "tests/test_experiments.py", "tests/test_networks.py",
                      "tests/test_rules.py"], cwd=DST, env={**os.environ, "PYTHONPATH": "src"},
                     capture_output=True, text=True)
print(res.stdout.strip().splitlines()[-1] if res.stdout.strip() else res.stderr[-2000:])
print("PATCH OK - open sagemaker_extension.ipynb and run X0 and X1" if res.returncode == 0
      else "TESTS FAILED - send me the output above")
