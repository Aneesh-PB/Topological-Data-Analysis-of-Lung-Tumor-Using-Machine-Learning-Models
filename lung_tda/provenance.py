"""Record enough environment and source information to reproduce an experiment."""
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform


def versions():
    result = {"python": platform.python_version()}
    for name in ["numpy", "scipy", "scikit-learn", "scikit-image", "Pillow", "gudhi", "ripser", "joblib"]:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


@lru_cache(maxsize=1)
def extraction_signature():
    import json
    digest = hashlib.sha256(json.dumps(versions(), sort_keys=True).encode())
    for name in ["config.py", "features.py", "preprocessing.py"]:
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()
