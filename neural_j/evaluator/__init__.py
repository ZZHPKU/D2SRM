"""Validation utilities with lazy public imports."""

from __future__ import annotations


__all__ = ["validate"]


def __getattr__(name: str):
    if name == "validate":
        from neural_j.evaluator.validation import validate

        return validate
    raise AttributeError(name)
