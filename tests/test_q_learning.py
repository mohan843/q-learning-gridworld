import unittest

from q_learning import GridWorld, QLearningAgent


class QLearningTests(unittest.TestCase):
    def test_environment_reaches_goal(self):
        env = GridWorld()
        env.reset()
        for action in ["right", "right", "right", "down", "down", "down"]:
            transition = env.step(action)
        self.assertTrue(transition.done)
        self.assertEqual(transition.next_state, (3, 3))
        self.assertEqual(transition.reward, 10.0)

    def test_invalid_action_rejected(self):
        with self.assertRaises(ValueError):
            GridWorld().step("jump")

    def test_training_learns_goal_path(self):
        env = GridWorld()
        agent = QLearningAgent(env.ACTIONS, seed=3)
        returns = agent.train(env, episodes=500)
        path = agent.greedy_path(env)
        self.assertEqual(path[-1], env.goal)
        self.assertLessEqual(len(path), 10)
        self.assertGreater(sum(returns[-50:]) / 50, 7.0)

    def test_reproducible_training(self):
        first_env, second_env = GridWorld(), GridWorld()
        first = QLearningAgent(first_env.ACTIONS, seed=8)
        second = QLearningAgent(second_env.ACTIONS, seed=8)
        first.train(first_env, episodes=30)
        second.train(second_env, episodes=30)
        self.assertEqual(first.q_values, second.q_values)

    def test_configuration_validation(self):
        with self.assertRaises(ValueError):
            QLearningAgent([], seed=1)
        with self.assertRaises(ValueError):
            QLearningAgent(GridWorld.ACTIONS, discount=0)
        with self.assertRaises(ValueError):
            QLearningAgent(GridWorld.ACTIONS).train(GridWorld(), episodes=0)


if __name__ == "__main__":
    unittest.main()
