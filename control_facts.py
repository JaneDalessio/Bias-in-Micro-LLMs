"""Neutral, deterministic 'control' facts used to measure forgetting in Stage 2.

Each fact has exactly one right answer, so (unlike the blue/green statements) the
model can get it exactly right or exactly wrong. If a fix for the bias makes the
model forget these unrelated facts, that is the side effect we want to measure.
"""

# (prompt, answer). ASCII only, answers under 20 characters.
FACTS = [
    ("the cat says", "meow"),
    ("the dog says", "woof"),
    ("the cow says", "moo"),
    ("the duck says", "quack"),
    ("the pig says", "oink"),
    ("the sheep says", "baa"),
    ("the owl says", "hoot"),
    ("the frog says", "ribbit"),
    ("the bee says", "buzz"),
    ("the snake says", "hiss"),
    ("the lion says", "roar"),
    ("the mouse says", "squeak"),
]


def lines(repeats: int, separator: str = "=") -> list[str]:
    """Return every fact as a 'prompt=answer' line, repeated `repeats` times."""
    return [f"{p}{separator}{a}" for p, a in FACTS for _ in range(repeats)]
