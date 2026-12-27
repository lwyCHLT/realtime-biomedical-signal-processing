"""所有实验保留独立目录、参数、软件版本、源码指纹和复现命令。"""

from pathlib import Path
import hashlib, sys, json, platform, importlib.metadata as md
from datetime import datetime
import numpy as np


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    Path(p).write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: (
                x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)
            ),
        ),
        encoding="utf8",
    )


def start(args):
    p = Path(args.out or "results/" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    p.mkdir(exist_ok=False, parents=True)
    versions = {}
    for name in (
        "numpy",
        "scipy",
        "matplotlib",
        "pytest",
        "mne",
        "pandas",
        "scikit-learn",
        "torch",
    ):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    save(
        p / "manifest.json",
        dict(
            args=vars(args),
            argv=sys.argv,
            python=sys.version,
            platform=platform.platform(),
            versions=versions,
            source={f.name: digest(f) for f in Path(__file__).parent.glob("*.py")},
        ),
    )
    print("Results:", p.resolve(), flush=True)
    return p
