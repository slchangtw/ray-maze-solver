import os
import random


class Discrete:
    def __init__(self, num_actions: int):
        """Discrete action space for num_actions."""
        self.n = num_actions

    def sample(self) -> int:
        return random.randint(0, self.n - 1)


class Environment:
    def __init__(self, n_row: int = 5, n_column: int = 5, *args, **kwargs):
        self.n_row = n_row
        self.n_column = n_column
        self.seeker = (0, 0)
        self.goal = (n_row - 1, n_column - 1)
        self.info = {"seeker": self.seeker, "goal": self.goal}

        self.action_space = Discrete(4)
        self.observation_space = Discrete(n_row * n_column)

    def reset(self) -> None:
        """Reset seeker position and return observations."""
        self.seeker = (0, 0)
        self.info = {"seeker": self.seeker, "goal": self.goal}

        return self.get_observation()

    def get_observation(self) -> int:
        """Encode the seeker position as integer"""
        return self.n_column * self.seeker[0] + self.seeker[1]

    def get_reward(self) -> int:
        """Reward finding the goal"""
        return 1 if self.seeker == self.goal else 0

    def is_done(self) -> bool:
        """We're done if we found the goal"""
        return self.seeker == self.goal

    def step(self, action: int) -> tuple[int, float, bool, dict]:
        """Take a step in a direction and return the new state, reward, done, and info."""
        if action == 0:  # move down
            self.seeker = (min(self.seeker[0] + 1, self.n_row - 1), self.seeker[1])
        elif action == 1:  # move left
            self.seeker = (self.seeker[0], max(self.seeker[1] - 1, 0))
        elif action == 2:  # move up
            self.seeker = (max(self.seeker[0] - 1, 0), self.seeker[1])
        elif action == 3:  # move right
            self.seeker = (self.seeker[0], min(self.seeker[1] + 1, self.n_column - 1))
        else:
            raise ValueError("Invalid action")

        obs = self.get_observation()
        rew = self.get_reward()
        done = self.is_done()
        self.info = {"seeker": self.seeker, "goal": self.goal}
        return obs, rew, done, self.info

    def render(self, *args, **kwargs):
        """Render the process of the seeker moving towards the goal."""
        os.system("cls" if os.name == "nt" else "clear")

        grid = [
            ["| " for _ in range(self.n_column)] + ["|\n"] for _ in range(self.n_row)
        ]
        grid[self.goal[0]][self.goal[1]] = "|G"
        grid[self.seeker[0]][self.seeker[1]] = "|S"
        print("".join(["".join(grid_row) for grid_row in grid]))
