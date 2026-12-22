"""Put `./` and `lib/` on the import path for the package's tests."""

import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (CODE, os.path.join(CODE, "lib")):
    if p not in sys.path:
        sys.path.insert(0, p)
