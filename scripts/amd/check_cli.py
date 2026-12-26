#!/usr/bin/env python3
"""Production CLI rejection checks, without a running HTTP listener."""
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile

binary = str(Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release/pegainfer")
model = Path(os.environ.get("PEGAINFER_MODEL_ROOT", "models")) / "Qwen3-0.6B"
checks = []
for flags, expected in [
    (["--tp-size", "2"], "requires --tp-size=1"),
    (["--cuda-graph=true"], "first release is eager"),
    (["--rocm-slots", "0"], "slots must be 1..16"),
    (["--rocm-max-context", "8193"], "context exceeds"),
]:
    result = subprocess.run([binary, "--model-path", str(model), *flags],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and expected in result.stdout + result.stderr, result
    checks.append({"flags": flags, "expected": expected, "passed": True})
with tempfile.TemporaryDirectory() as directory:
    for file in model.glob("*.json"):
        shutil.copyfile(file, Path(directory, file.name))
    config = json.loads((model / "config.json").read_text())
    for key, value, expected in [
        ("quantization_config", {"quant_method": "gptq"}, "quant_method gptq"),
        ("rope_parameters", {"rope_type": "yarn", "factor": 4.0}, "rope_parameters.rope_type yarn"),
    ]:
        Path(directory, "config.json").write_text(json.dumps({**config, key: value}))
        result = subprocess.run([binary, "--model-path", directory],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode != 0 and expected in result.stdout + result.stderr, result
        checks.append({"config": key, "expected": expected, "passed": True})
print(json.dumps(checks, indent=2))
