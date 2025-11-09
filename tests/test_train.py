from src.utils.policy import Policy
from src.utils.space import Environment
from src.utils.train import train_policy


class TestTrainPolicy:
    """Test cases for the train_policy function."""

    def test_train_policy_returns_policy(self):
        """Test that train_policy returns a Policy object."""
        env = Environment(n_row=3, n_column=3)
        policy = train_policy(env, num_episodes=10)

        assert isinstance(policy, Policy)
        assert policy.action_space.n == 4

    def test_train_policy_updates_policy(self):
        """Test that training updates the policy values."""
        env = Environment(n_row=3, n_column=3)
        initial_policy = Policy(env)

        # All values should be 0 initially
        assert all(
            all(val == 0 for val in row) for row in initial_policy.state_action_table
        )

        # Train for a few episodes
        trained_policy = train_policy(
            env, num_episodes=10, weight=0.1, discount_factor=0.9
        )

        # At least some values should have changed
        values_changed = any(
            any(val != 0 for val in row) for row in trained_policy.state_action_table
        )
        assert values_changed, "Policy values should have been updated during training"

    def test_train_policy_custom_parameters(self):
        """Test train_policy with custom parameters."""
        env = Environment(n_row=3, n_column=3)
        policy = train_policy(env, num_episodes=5, weight=0.2, discount_factor=0.8)

        assert isinstance(policy, Policy)

    def test_train_policy_small_episodes(self):
        """Test train_policy with minimal episodes."""
        env = Environment(n_row=3, n_column=3)
        policy = train_policy(env, num_episodes=1)

        assert isinstance(policy, Policy)
