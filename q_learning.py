"""Tabular Q-learning agent for a small deterministic GridWorld."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Transition:
    state: tuple[int, int]
    action: str
    reward: float
    next_state: tuple[int, int]
    done: bool


class GridWorld:
    ACTIONS = ("up", "right", "down", "left")
    MOVES = {"up": (-1, 0), "right": (0, 1), "down": (1, 0), "left": (0, -1)}

    def __init__(self, rows: int = 4, columns: int = 4, goal: tuple[int, int] = (3, 3)) -> None:
        if rows < 2 or columns < 2:
            raise ValueError("grid must have at least two rows and columns")
        if not (0 <= goal[0] < rows and 0 <= goal[1] < columns):
            raise ValueError("goal must be inside the grid")
        self.rows, self.columns, self.goal = rows, columns, goal
        self.reset()

    def reset(self) -> tuple[int, int]:
        self.state = (0, 0)
        return self.state

    def step(self, action: str) -> Transition:
        if action not in self.ACTIONS:
            raise ValueError(f"unknown action: {action}")
        row, column = self.state
        move_row, move_column = self.MOVES[action]
        next_state = (max(0, min(self.rows - 1, row + move_row)), max(0, min(self.columns - 1, column + move_column)))
        moved = next_state != self.state
        reward = 10.0 if next_state == self.goal else (-0.1 if moved else -0.5)
        done = next_state == self.goal
        transition = Transition(self.state, action, reward, next_state, done)
        self.state = next_state
        return transition


class QLearningAgent:
    """Epsilon-greedy tabular Q-learning agent."""

    def __init__(self, actions: Sequence[str], learning_rate: float = 0.2, discount: float = 0.95, epsilon: float = 1.0, seed: int = 7) -> None:
        if not actions or learning_rate <= 0 or not 0 < discount <= 1 or not 0 <= epsilon <= 1:
            raise ValueError("invalid Q-learning configuration")
        self.actions = tuple(actions)
        self.learning_rate, self.discount, self.epsilon = learning_rate, discount, epsilon
        self.rng = random.Random(seed)
        self.q_values: dict[tuple[int, int], dict[str, float]] = {}

    def _values(self, state: tuple[int, int]) -> dict[str, float]:
        return self.q_values.setdefault(state, {action: 0.0 for action in self.actions})

    def choose_action(self, state: tuple[int, int], explore: bool = True) -> str:
        values = self._values(state)
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        best = max(values.values())
        return self.rng.choice([action for action, value in values.items() if value == best])

    def update(self, transition: Transition) -> float:
        current = self._values(transition.state)
        next_values = self._values(transition.next_state)
        target = transition.reward if transition.done else transition.reward + self.discount * max(next_values.values())
        error = target - current[transition.action]
        current[transition.action] += self.learning_rate * error
        return error

    def train(self, environment: GridWorld, episodes: int = 500, max_steps: int = 100, epsilon_decay: float = 0.995) -> list[float]:
        if episodes < 1 or max_steps < 1 or not 0 < epsilon_decay <= 1:
            raise ValueError("episodes, max_steps, and epsilon_decay are invalid")
        returns = []
        for _ in range(episodes):
            state = environment.reset()
            total = 0.0
            for _ in range(max_steps):
                transition = environment.step(self.choose_action(state))
                self.update(transition)
                total += transition.reward
                state = transition.next_state
                if transition.done:
                    break
            returns.append(total)
            self.epsilon *= epsilon_decay
        return returns

    def greedy_path(self, environment: GridWorld, max_steps: int = 100) -> list[tuple[int, int]]:
        state = environment.reset()
        path = [state]
        for _ in range(max_steps):
            transition = environment.step(self.choose_action(state, explore=False))
            path.append(transition.next_state)
            state = transition.next_state
            if transition.done:
                break
        return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    environment = GridWorld()
    agent = QLearningAgent(environment.ACTIONS, seed=args.seed)
    returns = agent.train(environment, episodes=args.episodes)
    path = agent.greedy_path(environment)
    print(f"Episodes trained: {args.episodes}")
    print(f"Final epsilon: {agent.epsilon:.4f}")
    print(f"Last-50 average return: {sum(returns[-50:]) / min(50, len(returns)):.2f}")
    print("Greedy path: " + " -> ".join(f"({row},{column})" for row, column in path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
