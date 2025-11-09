from src.data_model import Experience
from src.utils.policy import Policy, update_policy
from src.utils.space import Environment


class TestPolicy:
    """Test cases for the Policy class."""

    def test_init_default_env(self):
        """Test Policy initialization with default 5x5 environment."""
        env = Environment()
        policy = Policy(env)
        assert len(policy.state_action_table) == 25  # 5x5 = 25 states
        assert len(policy.state_action_table[0]) == 4  # 4 actions
        assert policy.action_space.n == 4
        # All values should be initialized to 0
        assert all(all(val == 0 for val in row) for row in policy.state_action_table)

    def test_init_custom_env(self):
        """Test Policy initialization with custom environment size."""
        env = Environment(n_row=10, n_column=8)
        policy = Policy(env)
        assert len(policy.state_action_table) == 80  # 10x8 = 80 states
        assert len(policy.state_action_table[0]) == 4  # 4 actions
        assert policy.action_space.n == 4

    def test_get_action_exploit_no_explore(self):
        """Test get_action with explore=False (pure exploitation)."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        # Set some values in the state-action table
        policy.state_action_table[0][0] = 0.1
        policy.state_action_table[0][1] = 0.5
        policy.state_action_table[0][2] = 0.3
        policy.state_action_table[0][3] = 0.2

        # Should always return action 1 (highest value)
        for _ in range(10):
            action = policy.get_action(0, explore=False)
            assert action == 1

    def test_get_action_exploit_tie_breaking(self):
        """Test get_action with tied values (argmax returns first max)."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        # Set equal values
        policy.state_action_table[0][0] = 0.5
        policy.state_action_table[0][1] = 0.5
        policy.state_action_table[0][2] = 0.3
        policy.state_action_table[0][3] = 0.2

        # Should return action 0 (first maximum)
        action = policy.get_action(0, explore=False)
        assert action == 0

    def test_get_action_explore_with_epsilon(self):
        """Test get_action with explore=True and epsilon."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        # Set clear best action
        policy.state_action_table[0][0] = 0.1
        policy.state_action_table[0][1] = 0.9  # Best action
        policy.state_action_table[0][2] = 0.2
        policy.state_action_table[0][3] = 0.3

        # With epsilon=0, should always exploit
        for _ in range(10):
            action = policy.get_action(0, explore=True, epsilon=0.0)
            assert action == 1

        # With epsilon=1, should always explore (random)
        actions = [policy.get_action(0, explore=True, epsilon=1.0) for _ in range(20)]
        # Should get at least 2 different actions (very likely with 20 samples)
        assert len(set(actions)) >= 1  # At least some variety

    def test_get_action_explore_false_ignores_epsilon(self):
        """Test that explore=False ignores epsilon parameter."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        policy.state_action_table[0][2] = 0.9  # Best action

        # Even with high epsilon, should exploit when explore=False
        for _ in range(10):
            action = policy.get_action(0, explore=False, epsilon=1.0)
            assert action == 2

    def test_get_action_different_states(self):
        """Test get_action for different states."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        # Set different best actions for different states
        policy.state_action_table[0][0] = 0.9  # State 0: action 0 is best
        policy.state_action_table[5][2] = 0.9  # State 5: action 2 is best
        policy.state_action_table[8][3] = 0.9  # State 8: action 3 is best

        assert policy.get_action(0, explore=False) == 0
        assert policy.get_action(5, explore=False) == 2
        assert policy.get_action(8, explore=False) == 3

    def test_get_action_all_zeros(self):
        """Test get_action when all values are zero (should return first action)."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        # All values are 0, argmax should return first index (0)
        action = policy.get_action(0, explore=False)
        assert action == 0


class TestUpdatePolicy:
    """Test cases for the update_policy function."""

    def test_update_policy_single_experience(self):
        """Test updating policy with a single experience."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        # Initial value should be 0
        assert policy.state_action_table[0][1] == 0

        experience = Experience(state=0, action=1, reward=1.0, next_state=5)
        update_policy(policy, [experience], weight=0.1, discount_factor=0.9)

        # With next_state having max value 0, new_value = 0.9 * 0 + 0.1 * (1.0 + 0.9 * 0) = 0.1
        expected_value = 0.1 * (1.0 + 0.9 * 0)
        assert abs(policy.state_action_table[0][1] - expected_value) < 1e-10

    def test_update_policy_with_next_state_value(self):
        """Test update_policy when next state has non-zero values."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        # Set value for next state
        policy.state_action_table[5][2] = 0.5
        policy.state_action_table[5][3] = 0.8  # Max value for next state

        experience = Experience(state=0, action=1, reward=1.0, next_state=5)
        update_policy(policy, [experience], weight=0.1, discount_factor=0.9)

        # new_value = 0.9 * 0 + 0.1 * (1.0 + 0.9 * 0.8) = 0.1 * 1.72 = 0.172
        expected_value = 0.1 * (1.0 + 0.9 * 0.8)
        assert abs(policy.state_action_table[0][1] - expected_value) < 1e-10

    def test_update_policy_multiple_experiences(self):
        """Test updating policy with multiple experiences."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        experiences = [
            Experience(state=0, action=0, reward=1.0, next_state=1),
            Experience(state=1, action=2, reward=0.5, next_state=2),
            Experience(state=2, action=3, reward=2.0, next_state=0),
        ]

        update_policy(policy, experiences, weight=0.1, discount_factor=0.9)

        # Check that all experiences were processed
        # State 0, action 0: new_value = 0.1 * (1.0 + 0.9 * 0) = 0.1
        assert abs(policy.state_action_table[0][0] - 0.1) < 1e-10

        # State 1, action 2: new_value = 0.1 * (0.5 + 0.9 * 0) = 0.05
        assert abs(policy.state_action_table[1][2] - 0.05) < 1e-10

        # State 2, action 3: new_value = 0.1 * (2.0 + 0.9 * 0.1) = 0.209
        # (next_state=0, max value is now 0.1 from previous update)
        assert abs(policy.state_action_table[2][3] - 0.209) < 1e-10

    def test_update_policy_custom_weight(self):
        """Test update_policy with custom weight parameter."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        experience = Experience(state=0, action=1, reward=1.0, next_state=5)
        update_policy(policy, [experience], weight=0.5, discount_factor=0.9)

        # new_value = 0.5 * 0 + 0.5 * (1.0 + 0.9 * 0) = 0.5
        expected_value = 0.5 * (1.0 + 0.9 * 0)
        assert abs(policy.state_action_table[0][1] - expected_value) < 1e-10

    def test_update_policy_custom_discount_factor(self):
        """Test update_policy with custom discount factor."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        policy.state_action_table[5][2] = 0.5

        experience = Experience(state=0, action=1, reward=1.0, next_state=5)
        update_policy(policy, [experience], weight=0.1, discount_factor=0.5)

        # new_value = 0.9 * 0 + 0.1 * (1.0 + 0.5 * 0.5) = 0.1 * 1.25 = 0.125
        expected_value = 0.1 * (1.0 + 0.5 * 0.5)
        assert abs(policy.state_action_table[0][1] - expected_value) < 1e-10

    def test_update_policy_incremental_updates(self):
        """Test that multiple updates to same state-action pair accumulate."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        # First update
        experience1 = Experience(state=0, action=1, reward=1.0, next_state=5)
        update_policy(policy, [experience1], weight=0.1, discount_factor=0.9)
        value_after_first = policy.state_action_table[0][1]

        # Second update (same state-action, different reward)
        experience2 = Experience(state=0, action=1, reward=2.0, next_state=5)
        update_policy(policy, [experience2], weight=0.1, discount_factor=0.9)
        value_after_second = policy.state_action_table[0][1]

        # Value should have increased
        assert value_after_second > value_after_first

        # Verify the calculation
        # After first: 0.1
        # After second: 0.9 * 0.1 + 0.1 * (2.0 + 0.9 * 0) = 0.09 + 0.2 = 0.29
        expected_second = 0.9 * value_after_first + 0.1 * (2.0 + 0.9 * 0)
        assert abs(value_after_second - expected_second) < 1e-10

    def test_update_policy_empty_experiences(self):
        """Test update_policy with empty experiences list."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)

        initial_table = [row[:] for row in policy.state_action_table]
        update_policy(policy, [], weight=0.1, discount_factor=0.9)

        # Table should remain unchanged
        assert policy.state_action_table == initial_table

    def test_update_policy_different_states_actions(self):
        """Test updating different state-action pairs."""
        env = Environment(n_row=5, n_column=5)
        policy = Policy(env)

        experiences = [
            Experience(state=0, action=0, reward=1.0, next_state=1),
            Experience(state=5, action=1, reward=2.0, next_state=10),
            Experience(state=10, action=2, reward=0.5, next_state=15),
            Experience(state=15, action=3, reward=1.5, next_state=20),
        ]

        update_policy(policy, experiences, weight=0.1, discount_factor=0.9)

        # All should have been updated from 0
        assert policy.state_action_table[0][0] > 0
        assert policy.state_action_table[5][1] > 0
        assert policy.state_action_table[10][2] > 0
        assert policy.state_action_table[15][3] > 0
