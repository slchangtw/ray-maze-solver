import time

import ray

from ..data_model import Experience
from .policy import Policy
from .space import Environment


class Simulation:
    def __init__(self, env: Environment):
        """Simulates rollouts of an environment, given a policy to follow."""
        self.env = env

    def rollout(self, policy: Policy, render=False, explore=True, epsilon=0.1) -> list[Experience]:
        """Returns list of experiences for a policy rollout."""
        experiences: list[Experience] = []
        state = self.env.reset()
        done = False
        while not done:
            action = policy.get_action(state, explore, epsilon)
            next_state, reward, done, info = self.env.step(action)
            experiences.append(Experience(state, action, reward, next_state))
            state = next_state
            if render:
                time.sleep(0.1)
                self.env.render()

        return experiences


@ray.remote
class SimulationActor(Simulation):
    """Ray actor for a Simulation."""

    def __init__(self):
        env = Environment()
        super().__init__(env)
