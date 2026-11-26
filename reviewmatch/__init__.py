"""Review Match: read Goodreads reviews against a reader's own criteria."""

WEIGHT_LABELS = {
    -2: "Strongly dislike",
    -1: "Dislike",
    0: "Neutral",
    1: "Like",
    2: "Strongly like",
}

# Two contrasting readers from Milestone 3, for the demo.
PRESETS = {
    "Reader A: dark and obsessive": [
        ("Dark, gothic atmosphere", 2),
        ("Obsessive, all-consuming love", 2),
        ("Morally complex or unlikeable characters", 1),
        ("Romanticised abusive relationship", -1),
    ],
    "Reader B: likeable and hopeful": [
        ("Likeable main characters", 2),
        ("Healthy, respectful romance", 2),
        ("Happy ending", 2),
        ("Disturbing or cruel content", -1),
    ],
}
