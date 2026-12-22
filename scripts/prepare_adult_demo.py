"""Create the explicit leakage-safe Adult demonstration artifact."""

from __future__ import annotations

import json

from modelforge.adult_demo import prepare_adult_demo


if __name__ == "__main__":
    print(json.dumps(prepare_adult_demo(), indent=2, sort_keys=True))
