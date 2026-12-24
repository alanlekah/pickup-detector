"""Decides when a real person has picked up a phone line that was on hold."""

from .classifier import AudioClassifier, ChatModel
from .clips import Clip, ClipBuilder, Label
from .decide import Decision, HeardClip, PickupDetector, Verdict
from .prompts import Action, PromptDecision, Reply, read_prompt, resolve_prompt

__all__ = [
    "Action",
    "AudioClassifier",
    "ChatModel",
    "Clip",
    "ClipBuilder",
    "Decision",
    "HeardClip",
    "Label",
    "PickupDetector",
    "PromptDecision",
    "Reply",
    "Verdict",
    "read_prompt",
    "resolve_prompt",
]
