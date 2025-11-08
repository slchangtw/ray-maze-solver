import random

import numpy as np

from ..data_model import Experience
from .space import Environment


class Policy:
    def __init__(self, env: Environment):
        """A Policy suggests actions based on the current state.
        We do this by tracking the value of each state-action pair.
        """
        self.state_action_table = [
            [0 for _ in range(env.action_space.n)]
            for _ in range(env.observation_space.n)
        ]
        self.action_space = env.action_space

    def get_action(self, state, explore=True, epsilon=0.1) -> int:
        """Explore randomly or exploit the best value currently available."""
        if explore and random.uniform(0, 1) < epsilon:
            return self.action_space.sample()
        return np.argmax(self.state_action_table[state])


def update_policy(policy: Policy, experiences: list[Experience], weight=0.1, discount_factor=0.9) -> None:
    """Updates a given policy with a list of (state, action, reward, state)
    experiences."""
    for experience in experiences:
        next_max = np.max(policy.state_action_table[experience.next_state])
        value = policy.state_action_table[experience.state][experience.action]
        new_value = (1 - weight) * value + weight * (
            experience.reward + discount_factor * next_max
        )
        policy.state_action_table[experience.state][experience.action] = new_value
