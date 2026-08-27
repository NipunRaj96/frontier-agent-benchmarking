#!/usr/bin/env python3
import json
import os
import sys
import traceback
from pathlib import Path
import subprocess

def write_verifier_result(path: Path, result: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))

def main():
    verifier_log_dir = Path("/logs/verifier")
    verifier_log_dir.mkdir(parents=True, exist_ok=True)

    local_vr_path = Path("verifier_result.json")
    logs_vr_path = verifier_log_dir / "verifier_result.json"
    reward_txt_path = verifier_log_dir / "reward.txt"
    ctrf_path = verifier_log_dir / "ctrf.json"

    # Pre-seed failure defaults
    default_vr = {"rewards": {"score": 0.0}}
    write_verifier_result(local_vr_path, default_vr)
    write_verifier_result(logs_vr_path, default_vr)
    reward_txt_path.write_text("0\n")

    try:
        test_file = Path("/tests/test_outputs.py")
        if not test_file.exists():
            test_file = Path(__file__).parent / "test_outputs.py"

        cmd = [
            sys.executable, "-m", "pytest",
            f"--ctrf={ctrf_path}",
            str(test_file),
            "-rA", "-v"
        ]
        res = subprocess.run(cmd)
        score = 1.0 if res.returncode == 0 else 0.0

        vr = {
            "rewards": {"score": score},
            "verifier_message": "Tests completed successfully" if score == 1.0 else f"pytest failed with exit code {res.returncode}"
        }
        write_verifier_result(local_vr_path, vr)
        write_verifier_result(logs_vr_path, vr)
        reward_txt_path.write_text("1\n" if score == 1.0 else "0\n")
        sys.exit(res.returncode)

    except Exception as e:
        vr = {
            "rewards": {"score": 0.0},
            "verifier_message": f"Verifier encountered exception: {e}",
            "exception_info": {
                "exception_type": type(e).__name__,
                "traceback": traceback.format_exc()
            }
        }
        write_verifier_result(local_vr_path, vr)
        write_verifier_result(logs_vr_path, vr)
        reward_txt_path.write_text("0\n")
        sys.exit(1)

if __name__ == "__main__":
    main()
