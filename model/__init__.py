"""MICE encoders.

ProgressiveMultiScaleModel  stage 1 -- per-animal multi-scale temporal encoder.
MultiAnimalFoundationModel  stage 2 -- Perceiver social encoder over stage 1.
MultiScaleMouseFoundationModel  non-progressive baseline, used by `evaluate.py`.
"""
from .progressive_attention_model import (ProgressiveMultiScaleModel,
                                          ProgressiveALBERTBackbone)
from .social_encoder import MultiAnimalFoundationModel

__all__ = ["ProgressiveMultiScaleModel", "ProgressiveALBERTBackbone",
           "MultiAnimalFoundationModel"]
