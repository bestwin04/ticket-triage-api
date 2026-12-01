"""Synthetic support-ticket generator (deterministic given a seed)."""
from __future__ import annotations

import random

LABELS = ["billing", "technical", "account", "shipping", "feedback"]

_TEMPLATES = {
    "billing": [
        "I was charged twice for my {thing} this month",
        "Please refund the {thing} payment, it was billed by mistake",
        "My invoice shows the wrong amount for {thing}",
        "Credit card declined when paying for {thing}",
        "How do I update my billing address for the {thing} subscription",
        "I want to cancel and get my money back for {thing}",
    ],
    "technical": [
        "The app crashes every time I open {thing}",
        "Error 500 when I try to load the {thing} page",
        "{thing} is not working after the latest update",
        "I get a timeout while uploading in {thing}",
        "The {thing} feature freezes and the screen goes blank",
        "Bug: {thing} fails to sync with my phone",
    ],
    "account": [
        "I forgot my password and cannot log in to {thing}",
        "Please change the email address on my {thing} account",
        "My account is locked after too many login attempts on {thing}",
        "How do I enable two factor authentication for {thing}",
        "I want to delete my {thing} profile permanently",
        "Cannot reset password, the reset link for {thing} expired",
    ],
    "shipping": [
        "My {thing} order has not arrived yet",
        "The tracking for my {thing} package has not updated in a week",
        "Delivery of {thing} was sent to the wrong address",
        "My {thing} arrived damaged in the box",
        "When will my {thing} be shipped",
        "Package with {thing} marked delivered but I never received it",
    ],
    "feedback": [
        "I love the new {thing}, great work",
        "It would be nice to have dark mode in {thing}",
        "Suggestion: add an export option to {thing}",
        "Thanks for the quick help with {thing}, fantastic service",
        "The {thing} design could be more intuitive in my opinion",
        "Please consider adding more filters to {thing}",
    ],
}
_THINGS = ["dashboard", "premium plan", "mobile app", "wireless headphones", "laptop stand",
           "monthly plan", "report builder", "smart watch", "checkout", "subscription"]
_FILLERS = ["", "", "hi team,", "hello,", "urgent:", "please help.", "thanks in advance", "regards"]


def generate_tickets(n_per_class: int = 60, seed: int = 42) -> tuple[list[str], list[str]]:
    if n_per_class < 1:
        raise ValueError("n_per_class must be >= 1")
    rng = random.Random(seed)
    texts, labels = [], []
    for label in LABELS:
        for _ in range(n_per_class):
            core = rng.choice(_TEMPLATES[label]).format(thing=rng.choice(_THINGS))
            filler = rng.choice(_FILLERS)
            text = f"{filler} {core}".strip() if rng.random() < 0.5 else f"{core} {filler}".strip()
            texts.append(text)
            labels.append(label)
    order = list(range(len(texts)))
    rng.shuffle(order)
    return [texts[i] for i in order], [labels[i] for i in order]
