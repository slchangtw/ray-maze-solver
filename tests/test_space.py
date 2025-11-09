import pytest

from src.utils.space import Discrete, Environment


class TestDiscrete:
    """Test cases for the Discrete class."""

    def test_init(self):
        """Test Discrete initialization."""
        space = Discrete(4)
        assert space.n == 4

    def test_sample(self):
        """Test that sample returns valid action indices."""
        space = Discrete(4)
        for _ in range(100):
            action = space.sample()
            assert 0 <= action < 4

    def test_sample_different_sizes(self):
        """Test sample with different action space sizes."""
        for n in [1, 5, 10, 100]:
            space = Discrete(n)
            action = space.sample()
            assert 0 <= action < n


class TestEnvironment:
    """Test cases for the Environment class."""

    def test_init_default(self):
        """Test Environment initialization with default 5x5 grid."""
        env = Environment()
        assert env.n_row == 5
        assert env.n_column == 5
        assert env.seeker == (0, 0)
        assert env.goal == (4, 4)
        assert env.action_space.n == 4
        assert env.observation_space.n == 25

    def test_init_custom_size(self):
        """Test Environment initialization with custom grid size."""
        env = Environment(n_row=10, n_column=8)
        assert env.n_row == 10
        assert env.n_column == 8
        assert env.seeker == (0, 0)
        assert env.goal == (9, 7)
        assert env.observation_space.n == 80

    def test_init_rectangular_grid(self):
        """Test Environment with rectangular grid."""
        env = Environment(n_row=3, n_column=7)
        assert env.n_row == 3
        assert env.n_column == 7
        assert env.goal == (2, 6)
        assert env.observation_space.n == 21

    def test_reset(self):
        """Test reset method."""
        env = Environment()
        # Move seeker away from start
        env.seeker = (3, 3)
        obs = env.reset()
        assert env.seeker == (0, 0)
        assert obs == 0

    def test_get_observation(self):
        """Test observation encoding."""
        env = Environment(n_row=5, n_column=5)

        # Test various positions
        test_cases = [
            ((0, 0), 0),
            ((0, 1), 1),
            ((1, 0), 5),
            ((1, 1), 6),
            ((4, 4), 24),
        ]

        for position, expected_obs in test_cases:
            env.seeker = position
            assert env.get_observation() == expected_obs

    def test_get_observation_custom_size(self):
        """Test observation encoding with custom grid size."""
        env = Environment(n_row=3, n_column=7)

        # Test various positions
        test_cases = [
            ((0, 0), 0),
            ((0, 6), 6),
            ((1, 0), 7),
            ((2, 6), 20),
        ]

        for position, expected_obs in test_cases:
            env.seeker = position
            assert env.get_observation() == expected_obs

    def test_get_reward_not_at_goal(self):
        """Test reward when seeker is not at goal."""
        env = Environment()
        env.seeker = (0, 0)
        assert env.get_reward() == 0

        env.seeker = (2, 2)
        assert env.get_reward() == 0

    def test_get_reward_at_goal(self):
        """Test reward when seeker reaches goal."""
        env = Environment()
        env.seeker = env.goal
        assert env.get_reward() == 1

    def test_is_done_not_at_goal(self):
        """Test is_done when seeker is not at goal."""
        env = Environment()
        env.seeker = (0, 0)
        assert env.is_done() is False

        env.seeker = (2, 2)
        assert env.is_done() is False

    def test_is_done_at_goal(self):
        """Test is_done when seeker reaches goal."""
        env = Environment()
        env.seeker = env.goal
        assert env.is_done() is True

    def test_step_move_down(self):
        """Test step action 0 (move down)."""
        env = Environment()
        env.seeker = (1, 2)
        obs, rew, done, info = env.step(0)
        assert env.seeker == (2, 2)
        assert obs == env.get_observation()
        assert rew == 0
        assert done is False

    def test_step_move_left(self):
        """Test step action 1 (move left)."""
        env = Environment()
        env.seeker = (2, 2)
        obs, rew, done, info = env.step(1)
        assert env.seeker == (2, 1)
        assert obs == env.get_observation()
        assert rew == 0
        assert done is False

    def test_step_move_up(self):
        """Test step action 2 (move up)."""
        env = Environment()
        env.seeker = (2, 2)
        obs, rew, done, info = env.step(2)
        assert env.seeker == (1, 2)
        assert obs == env.get_observation()
        assert rew == 0
        assert done is False

    def test_step_move_right(self):
        """Test step action 3 (move right)."""
        env = Environment()
        env.seeker = (2, 2)
        obs, rew, done, info = env.step(3)
        assert env.seeker == (2, 3)
        assert obs == env.get_observation()
        assert rew == 0
        assert done is False

    def test_step_boundary_down(self):
        """Test step action 0 respects bottom boundary."""
        env = Environment(n_row=5, n_column=5)
        env.seeker = (4, 2)
        obs, rew, done, info = env.step(0)
        assert env.seeker == (4, 2)  # Should not move beyond boundary

    def test_step_boundary_left(self):
        """Test step action 1 respects left boundary."""
        env = Environment(n_row=5, n_column=5)
        env.seeker = (2, 0)
        obs, rew, done, info = env.step(1)
        assert env.seeker == (2, 0)  # Should not move beyond boundary

    def test_step_boundary_up(self):
        """Test step action 2 respects top boundary."""
        env = Environment(n_row=5, n_column=5)
        env.seeker = (0, 2)
        obs, rew, done, info = env.step(2)
        assert env.seeker == (0, 2)  # Should not move beyond boundary

    def test_step_boundary_right(self):
        """Test step action 3 respects right boundary."""
        env = Environment(n_row=5, n_column=5)
        env.seeker = (2, 4)
        obs, rew, done, info = env.step(3)
        assert env.seeker == (2, 4)  # Should not move beyond boundary

    def test_step_boundary_custom_size(self):
        """Test boundary behavior with custom grid size."""
        env = Environment(n_row=3, n_column=7)

        # Test right boundary
        env.seeker = (1, 6)
        env.step(3)
        assert env.seeker == (1, 6)

        # Test bottom boundary
        env.seeker = (2, 3)
        env.step(0)
        assert env.seeker == (2, 3)

    def test_step_reaches_goal(self):
        """Test step when seeker reaches goal."""
        env = Environment(n_row=5, n_column=5)
        env.seeker = (3, 4)
        obs, rew, done, info = env.step(0)  # Move down to (4, 4)
        assert env.seeker == (4, 4)
        assert rew == 1
        assert done is True

    def test_step_invalid_action(self):
        """Test step with invalid action raises ValueError."""
        env = Environment()
        with pytest.raises(ValueError, match="Invalid action"):
            env.step(4)

        with pytest.raises(ValueError, match="Invalid action"):
            env.step(-1)

    def test_step_info_dict(self):
        """Test that step returns correct info dictionary."""
        env = Environment()
        obs, rew, done, info = env.step(0)
        assert "seeker" in info
        assert "goal" in info
        assert info["seeker"] == env.seeker
        assert info["goal"] == env.goal

    def test_render_no_error(self):
        """Test that render method executes without error."""
        env = Environment(n_row=3, n_column=3)
        # Just check it doesn't raise an exception
        env.render()

    def test_multiple_steps(self):
        """Test multiple consecutive steps."""
        env = Environment(n_row=5, n_column=5)
        env.reset()

        # Move right twice, then down twice
        env.step(3)  # right
        assert env.seeker == (0, 1)
        env.step(3)  # right
        assert env.seeker == (0, 2)
        env.step(0)  # down
        assert env.seeker == (1, 2)
        env.step(0)  # down
        assert env.seeker == (2, 2)
