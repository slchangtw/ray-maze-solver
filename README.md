## Ray Maze Solver

This is a simple maze solver that uses Q-Learning with Ray to find the shortest path from the start to the goal. The code is adapted from [Chapter 3](https://github.com/maxpumperla/learning_ray/blob/main/notebooks/ch_03_core_app.ipynb) of the book [Learning Ray](https://learning.oreilly.com/library/view/learning-ray/9781098117214).

## Setup and Run the Application

Ensure you have [uv](https://docs.astral.sh/uv/) installed.

```bash
uv sync
```

Run the application:

```bash
uv run src/main.py
```

## How It Works

The training process follows these steps:

1. **Initialization**: A policy is created with a state-action value table initialized to zeros. This table stores the expected value of taking each action in each state.

2. **Episode Execution**: For each training episode:
   - The environment resets to a starting position
   - The agent follows the current policy (with exploration) to navigate from start to goal
   - Each step generates an experience tuple: `[state, action, reward, next_state]`
   - The complete sequence of experiences (the journey) is collected

3. **Policy Update**: After each episode, the collected experiences are used to update the state-action value table using the Q-learning formula:
   - For each experience, the value is updated as a weighted average: `new_value = 0.9 × old_value + 0.1 × (reward + 0.9 × next_max)`
   - This blends the old knowledge (90%) with new information (10%) from the experience
   - Values propagate backward from the goal state as the agent learns which actions lead to rewards

4. **Iterative Improvement**: The updated policy is used in the next episode, potentially taking different (and better) paths based on the improved value estimates.

5. **Convergence**: This process repeats for `N` episodes (default: 10,000), gradually improving the policy until it learns the optimal path to the goal.
