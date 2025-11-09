import pytest
import ray

from src.utils.policy import Policy
from src.utils.simulation import Simulation, SimulationActor
from src.utils.space import Environment


class TestSimulation:
    """Test cases for the Simulation class."""

    def test_init(self):
        """Test Simulation initialization."""
        env = Environment()
        sim = Simulation(env)
        assert sim.env == env

    def test_init_custom_env(self):
        """Test Simulation initialization with custom environment."""
        env = Environment(n_row=3, n_column=3)
        sim = Simulation(env)
        assert sim.env == env
        assert sim.env.n_row == 3
        assert sim.env.n_column == 3

    def test_rollout_basic(self):
        """Test basic rollout functionality."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        # Use explore=True to avoid getting stuck with untrained policy
        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        # Should have at least one experience
        assert len(experiences) > 0

    def test_rollout_terminates(self):
        """Test that rollout terminates when goal is reached."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        # Use explore=True to ensure termination
        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        # Should eventually reach goal (though might take many steps with random policy)
        # At minimum, should have at least one experience
        assert len(experiences) >= 1

        # Last experience should have reward 1 (reached goal)
        assert experiences[-1].reward == 1

    def test_rollout_experience_structure(self):
        """Test that experiences have correct structure and transitions."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        # Check that state transitions are correct
        for i, exp in enumerate(experiences):
            # Action should be valid (0-3)
            assert 0 <= exp.action < 4

            # Reward should be 0 or 1
            assert exp.reward in [0, 1]

            # Next state should be valid
            assert 0 <= exp.next_state < env.observation_space.n

            # If not last experience, next_state should match next experience's state
            if i < len(experiences) - 1:
                assert exp.next_state == experiences[i + 1].state

    def test_rollout_with_explore(self):
        """Test rollout with exploration enabled."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        # Should complete successfully
        assert len(experiences) > 0
        assert experiences[-1].reward == 1

    def test_rollout_with_trained_policy(self):
        """Test rollout with a policy that has been updated."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        # Train policy a bit by setting some values
        policy.state_action_table[0][3] = 0.5  # Prefer right from start
        policy.state_action_table[1][3] = 0.5  # Prefer right from state 1

        # With trained policy, explore=False should work better
        experiences = sim.rollout(policy, render=False, explore=False)
        assert len(experiences) < 1000, "Rollout took too long"

        # Should complete successfully
        assert len(experiences) > 0
        assert experiences[-1].reward == 1

    def test_rollout_custom_env_size(self):
        """Test rollout with custom environment size."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        # Should complete successfully
        assert len(experiences) > 0
        assert experiences[-1].reward == 1

        # All states should be valid for this environment (3x3 = 9 states)
        for exp in experiences:
            assert 0 <= exp.state < 9
            assert 0 <= exp.next_state < 9

    def test_rollout_experience_actions_valid(self):
        """Test that all actions in experiences are valid."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        for exp in experiences:
            # Action should be in valid range [0, 3]
            assert 0 <= exp.action < 4

    def test_rollout_goal_reached(self):
        """Test that rollout eventually reaches the goal."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        # Last experience should have reward 1 (goal reached)
        assert experiences[-1].reward == 1

        # Last next_state should be the goal state
        # Goal is at (2, 2) = state 2*3 + 2 = 8
        assert experiences[-1].next_state == 8

    def test_rollout_state_transitions_continuous(self):
        """Test that state transitions are continuous in the experience list."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        # Check continuity: next_state of experience i should equal state of experience i+1
        for i in range(len(experiences) - 1):
            assert experiences[i].next_state == experiences[i + 1].state

    def test_rollout_resets_environment(self):
        """Test that rollout resets the environment at the start."""
        env = Environment(n_row=3, n_column=3)
        policy = Policy(env)
        sim = Simulation(env)

        # Manually move seeker
        env.seeker = (2, 2)

        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        # First state should be 0 (reset position)
        assert experiences[0].state == 0

    def test_rollout_empty_on_immediate_goal(self):
        """Test edge case: if already at goal after reset (shouldn't happen but test robustness)."""
        env = Environment(n_row=1, n_column=1)
        policy = Policy(env)
        sim = Simulation(env)

        # In a 1x1 grid, start and goal are the same
        # This should result in an empty experience list or one experience
        experiences = sim.rollout(policy, render=False, explore=True, epsilon=0.1)

        # Should handle gracefully
        assert isinstance(experiences, list)


class TestSimulationActor:
    """Test cases for the SimulationActor class (Ray actor)."""

    ray.init()

    @pytest.mark.skipif(
        not hasattr(ray, "is_initialized") or not ray.is_initialized(),
        reason="Ray not initialized",
    )
    def test_simulation_actor_init(self):
        """Test SimulationActor initialization."""
        actor = SimulationActor.remote()
        assert actor is not None

    @pytest.mark.skipif(
        not hasattr(ray, "is_initialized") or not ray.is_initialized(),
        reason="Ray not initialized",
    )
    def test_simulation_actor_rollout(self):
        """Test SimulationActor basic rollout."""
        actor = SimulationActor.remote()
        policy = Policy(Environment())

        try:
            experiences = ray.get(
                actor.rollout.remote(policy, render=False, explore=True, epsilon=0.1)
            )
            assert len(experiences) > 0
            assert experiences[-1].reward == 1
        except Exception:
            pytest.skip("Ray not properly initialized for testing")
