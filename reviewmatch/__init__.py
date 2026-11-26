"""Review Match: read Goodreads reviews against a reader's own criteria."""

WEIGHT_LABELS = {
    -2: "Strongly dislike",
    -1: "Dislike",
    0: "Neutral",
    1: "Like",
    2: "Strongly like",
}

# Two readers with very different tastes, for the demo. Each mixes content and writing style.
PRESETS = {
    "Romance & fantasy": [
        ("Slow-burn romance", 2),
        ("Magic and fantasy world-building", 2),
        ("Lyrical, descriptive writing", 1),
        ("Dry or academic writing style", -2),
        ("Bleak or tragic ending", -1),
    ],
    "History": [
        ("Historically accurate setting and detail", 2),
        ("Real historical events or people", 2),
        ("Clear, precise writing", 1),
        ("Romance as the main plot", -1),
        ("Magic or supernatural elements", -2),
        ("Flowery, overwritten prose", -1),
    ],
}
