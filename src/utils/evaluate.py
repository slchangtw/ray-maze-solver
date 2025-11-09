from .policy import Policy
from .simulation import Simulation
from .space import Environment


def evaluate_policy(env: Environment, policy: Policy, num_episodes=10):
    """Evaluate a trained policy through rollouts."""
    simulation = Simulation(env)
    steps = 0

    for _ in range(num_episodes):
        experiences = simulation.rollout(policy, render=True, explore=False)
        steps += len(experiences)

    print(
        f"{steps / num_episodes} steps on average "
        f"for a total of {num_episodes} episodes."
    )

    return steps / num_episodes
