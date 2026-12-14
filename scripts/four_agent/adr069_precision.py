"""Qwen4-only intermediate classification. Inkling pins the shared gate module."""
import math
import re


def diagnostic_norm(policy, domain, mode, site, metric, value):
    """Only a finite BF16/F32 norm at a known internal site is report-only."""
    rule = policy['intermediate_norms']
    return (mode == rule['diagnostic_mode'] and metric in rule['metrics']
            and type(value) in (int, float) and math.isfinite(value) and value >= 0
            and re.fullmatch(rule['sites'][domain], site) is not None)
