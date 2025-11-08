from dataclasses import dataclass


@dataclass
class Experience:
    state: int
    action: int
    reward: float
    next_state: int