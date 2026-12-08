#!/usr/bin/env python3
"""Gates 5-6 (PROTOCOL §4): are two P-B rows files equal, array by array? Prints JSON. Needs numpy (kld venv)."""
import json
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
keys = sorted(set(a.files) | set(b.files))
diff = [k for k in keys if k not in a.files or k not in b.files or not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f")]
print(json.dumps({"a": sys.argv[1], "b": sys.argv[2], "arrays": len(keys), "rows": int(a["kl"].shape[0]),
                  "differing_arrays": diff, "equal": not diff}))
