import json
import os
import pathlib
import sys
import time

with open(os.environ["FAKE_DRIVER_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\n")

if "FAKE_DRIVER_ENV_LOG" in os.environ:
    with open(os.environ["FAKE_DRIVER_ENV_LOG"], "a") as log:
        log.write(json.dumps({k: os.environ.get(k) for k in ("LD_LIBRARY_PATH", "PYTHONPATH", "CONTEXT_BACKEND")}) + "\n")

if "--local-dir" in sys.argv:
    local_dir = pathlib.Path(sys.argv[sys.argv.index("--local-dir") + 1])
    (local_dir / "charts").mkdir(parents=True, exist_ok=True)
    (local_dir / "charts" / "fake.png").write_bytes(b"\x89PNG fake")
    (local_dir / "fake_summary.csv").write_text("n,mean\n1,2.0\n")

if "--dry-run" in sys.argv and "FAKE_DRIVER_DRY_RUN_SLEEP_S" in os.environ:
    time.sleep(float(os.environ["FAKE_DRIVER_DRY_RUN_SLEEP_S"]))

if "--dry-run" in sys.argv:
    print("DRY RUN")
else:
    print("RAN")
