# -*- coding: utf-8 -*-
"""Single source of truth for the frozen production 600-s transition policy.

Written by stage8_transition_check.py into q4_transition_check.json under
"final_policy". All downstream study scripts read it from there.
"""
import json

import config as q4config


def be_restart_at_early_end() -> bool:
    path = q4config.Q4_ROOT / "q4_transition_check.json"
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return bool(doc.get("final_policy", {}).get("be_restart_at_early_end", False))
