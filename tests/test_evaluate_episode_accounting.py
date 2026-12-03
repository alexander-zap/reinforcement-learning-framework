"""Agent.evaluate on gym/VecEnv environments: episode quota and evaluation metric logging."""

from functools import partial

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_framework.agent import base_agent
from rl_framework.agent.base_agent import Agent
from rl_framework.util import DummyConnector, EnvironmentProcess


class CountingEnv(gym.Env):
    """One-step episodes; the k-th episode (from 0) has reward k and step metric k."""

    observation_space = spaces.Box(-1, 1, (1,), np.float32)
    action_space = spaces.Discrete(2)

    def __init__(self):
        self.episodes = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, np.float32), {}

    def step(self, action):
        value = float(self.episodes)
        self.episodes += 1
        return np.zeros(1, np.float32), value, True, False, {"step_metric_x": value}


class ConstantActionAgent(Agent):
    algorithm = None

    def __init__(self):
        super().__init__(algorithm_class=None, algorithm_parameters=None, features_extractor=None)

    def choose_action(self, observation, deterministic, *args, **kwargs):
        return 0

    save_policy_as_onnx = save_to_file = load_from_file = None


class RecordingConnector(DummyConnector):
    def __init__(self):
        super().__init__()
        self.scalars = []

    def log_value_with_timestep(self, timestep, value_scalar, value_name, title_name=None):
        self.scalars.append((title_name or value_name, value_name, timestep, float(value_scalar)))


def evaluate(environments, n_eval_episodes, connector=None):
    return ConstantActionAgent().evaluate(
        evaluation_environments=environments,
        n_eval_episodes=n_eval_episodes,
        connector=connector or DummyConnector(),
        logging_frequency=1,
    )


def test_evaluate_averages_exactly_the_requested_episodes():
    mean_reward, _ = evaluate([CountingEnv()], n_eval_episodes=4)

    assert mean_reward == np.mean([0, 1, 2, 3])


def test_evaluation_logs_each_window_at_the_count_of_evaluated_episodes():
    connector = RecordingConnector()
    ConstantActionAgent().evaluate(
        evaluation_environments=[CountingEnv()], n_eval_episodes=4, connector=connector, logging_frequency=2
    )

    means = [(step, value) for _, series, step, value in connector.scalars if series == "Mean - x"]
    rewards = [(step, value) for title, _, step, value in connector.scalars if title == "Evaluation - Episode reward"]
    assert means == [(2, 0.5), (4, 2.5)]  # episodes 0-1 and 2-3
    assert rewards == means


class FixedLengthEnv(gym.Env):
    """Episodes of `length` steps, each with return `length`."""

    observation_space = spaces.Box(-1, 1, (1,), np.float32)
    action_space = spaces.Discrete(2)

    def __init__(self, length):
        self.length, self.t = length, 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(1, np.float32), {}

    def step(self, action):
        self.t += 1
        return np.zeros(1, np.float32), 1.0, self.t >= self.length, False, {}


@pytest.mark.parametrize(
    "make_environments",
    [
        lambda: [FixedLengthEnv(1), FixedLengthEnv(5)],
        lambda: [DummyVecEnv([lambda: FixedLengthEnv(1)]), DummyVecEnv([lambda: FixedLengthEnv(5)])],
        lambda: [(FixedLengthEnv(1), partial(FixedLengthEnv, 1)), (FixedLengthEnv(5), partial(FixedLengthEnv, 5))],
    ],
    ids=["gym-envs", "vec-envs", "environment-factories"],
)
def test_environments_with_short_episodes_are_not_over_represented(make_environments):
    mean_reward, std_reward = evaluate(make_environments(), n_eval_episodes=4)

    assert (mean_reward, std_reward) == (3.0, 2.0)  # 2 episodes of return 1 and 2 of return 5


def test_factories_without_episodes_to_contribute_are_not_instantiated(monkeypatch):
    created = []

    def recording_environment_process(environment_function):
        created.append(1)
        return EnvironmentProcess(environment_function)

    monkeypatch.setattr(base_agent, "EnvironmentProcess", recording_environment_process)
    evaluate([(CountingEnv(), CountingEnv) for _ in range(5)], n_eval_episodes=2)

    assert len(created) == 2


@pytest.mark.parametrize("n_eval_episodes", [0, -1])
def test_evaluate_requires_at_least_one_episode(n_eval_episodes):
    with pytest.raises(ValueError, match="at least 1"):
        evaluate([CountingEnv()], n_eval_episodes=n_eval_episodes)


def test_evaluation_metrics_of_different_environments_do_not_collide():
    connector = RecordingConnector()
    evaluate([DummyVecEnv([CountingEnv]), DummyVecEnv([CountingEnv])], n_eval_episodes=4, connector=connector)

    points = [(title, series, step) for title, series, step, _ in connector.scalars]
    assert points
    assert len(points) == len(set(points))


def test_evaluation_step_metric_means_cover_only_the_logging_window():
    connector = RecordingConnector()
    evaluate([CountingEnv()], n_eval_episodes=3, connector=connector)

    means = [value for _, series, _, value in connector.scalars if series == "Mean - x"]
    assert means == list(range(len(means)))
    assert len(means) >= 3


def test_logged_evaluation_metrics_cover_only_the_requested_episodes():
    connector = RecordingConnector()
    ConstantActionAgent().evaluate(
        evaluation_environments=[DummyVecEnv([lambda: FixedLengthEnv(1), lambda: FixedLengthEnv(5)])],
        n_eval_episodes=4,
        connector=connector,
        logging_frequency=10,
    )

    rewards = [(step, value) for title, _, step, value in connector.scalars if title == "Evaluation - Episode reward"]
    assert rewards == [(4, 3.0)]  # 2 episodes of return 1 and 2 of return 5, not the extra short ones
