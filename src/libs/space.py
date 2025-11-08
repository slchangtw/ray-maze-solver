import os
import random


class Discrete:
    def __init__(self, num_actions: int):
        """Discrete action space for num_actions."""
        self.n = num_actions

    def sample(self) -> int:
        return random.randint(0, self.n - 1)


class Environment:
    def __init__(self, *args, **kwargs):
        self.seeker, self.goal = (0, 0), (4, 4)
        self.info = {"seeker": self.seeker, "goal": self.goal}

        self.action_space = Discrete(4)
        self.observation_space = Discrete(5 * 5)

    def reset(self) -> None:
        """Reset seeker position and return observations."""
        self.seeker = (0, 0)

        return self.get_observation()

    def get_observation(self) -> int:
        """Encode the seeker position as integer"""
        return 5 * self.seeker[0] + self.seeker[1]

    def get_reward(self) -> int:
        """Reward finding the goal"""
        return 1 if self.seeker == self.goal else 0

    def is_done(self) -> bool:
        """We're done if we found the goal"""
        return self.seeker == self.goal

    def step(self, action: int) -> tuple[int, float, bool, dict]:
        """Take a step in a direction and return the new state, reward, done, and info."""
        if action == 0:  # move down
            self.seeker = (min(self.seeker[0] + 1, 4), self.seeker[1])
        elif action == 1:  # move left
            self.seeker = (self.seeker[0], max(self.seeker[1] - 1, 0))
        elif action == 2:  # move up
            self.seeker = (max(self.seeker[0] - 1, 0), self.seeker[1])
        elif action == 3:  # move right
            self.seeker = (self.seeker[0], min(self.seeker[1] + 1, 4))
        else:
            raise ValueError("Invalid action")

        obs = self.get_observation()
        rew = self.get_reward()
        done = self.is_done()
        return obs, rew, done, self.info

    def render(self, *args, **kwargs):
        """Render the process of the seeker moving towards the goal."""
        os.system("cls" if os.name == "nt" else "clear")

        grid = [["| " for _ in range(5)] + ["|\n"] for _ in range(5)]
        grid[self.goal[0]][self.goal[1]] = "|G"
        grid[self.seeker[0]][self.seeker[1]] = "|S"
        print("".join(["".join(grid_row) for grid_row in grid]))
