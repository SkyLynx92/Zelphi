"""Subgroup slicing, fairness, and bias auditing utilities."""

from ml.fairness.auditor import (
    FairnessValidationError,
    compute_fairness_audit,
    prepare_slice_groups,
)

__all__ = [
    "FairnessValidationError",
    "compute_fairness_audit",
    "prepare_slice_groups",
]
