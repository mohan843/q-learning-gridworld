# Q-Learning GridWorld

A dependency-free reinforcement-learning mini-project implementing tabular Q-learning for a deterministic GridWorld. The agent learns a shortest path to a goal using rewards, exploration, and temporal-difference updates.

## Overview

Reinforcement learning trains an agent through interaction rather than labeled examples. This project exposes the core Q-learning loop: choose an epsilon-greedy action, observe a reward and next state, and update the state-action value estimate.

## Problem statement

Learn a policy that navigates a grid from the start cell to a goal cell while balancing exploration of unfamiliar actions with exploitation of learned values.

## Features

- Tabular Q-learning with temporal-difference updates.
- Epsilon-greedy exploration and configurable decay.
- Discounted future rewards and learning rate.
- Deterministic GridWorld with boundary penalties and goal reward.
- Greedy policy path inspection after training.
- Unit tests for environment dynamics, learning, reproducibility, and validation.

## Technology stack

- Python 3.10+
- Reinforcement learning
- Q-learning and temporal-difference learning
- Epsilon-greedy exploration
- Python `random`, `dataclasses`, and `argparse`
- Standard library only

## Installation

```bash
git clone https://github.com/mohan843/q-learning-gridworld.git
cd q-learning-gridworld
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Execution

Train the agent and inspect its learned path:

```bash
python q_learning.py --episodes 500 --seed 7
```

Use the Python API:

```python
from q_learning import GridWorld, QLearningAgent

environment = GridWorld()
agent = QLearningAgent(environment.ACTIONS, seed=7)
agent.train(environment, episodes=500)
print(agent.greedy_path(environment))
```

## Sample output

```text
Episodes trained: 500
Final epsilon: 0.0816
Last-50 average return: 9.42
Greedy path: (0,0) -> (0,1) -> (0,2) -> (1,2) -> (1,3) -> (2,3) -> (3,3)
```

Exact returns and tie-broken paths can vary with the random seed.

## Testing

```bash
python -m unittest discover -s tests -v
```

## How it works

For a transition `(state, action, reward, next_state)`, Q-learning updates the current value toward `reward + discount * max(Q(next_state, action))`. Terminal transitions use only the immediate reward. Epsilon-greedy selection initially explores randomly and gradually exploits actions with higher learned values.

## Limitations and responsible use

This toy environment has a small discrete state space and deterministic dynamics. Real reinforcement-learning problems may be partially observed, stochastic, high-dimensional, and expensive to explore. Exploration can be unsafe in real systems, so policies require simulation, constraints, offline evaluation, and human oversight before deployment.

## Future improvements

- Add obstacles, stochastic transitions, and configurable reward maps.
- Implement SARSA and compare on-policy versus off-policy learning.
- Add double Q-learning to reduce overestimation.
- Export learning curves and Q-tables.
- Extend to visual environments and deep Q-networks.
