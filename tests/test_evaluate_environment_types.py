"""Agent.evaluate on every supported environment type, with features extractor preprocessing and metric logging."""

import os
from functools import partial

import numpy as np
import pettingzoo
import pettingzoo.utils
import pytest
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_framework.agent import base_agent
from rl_framework.util import EnvironmentProcess, FeaturesExtractor
from tests.toys import (
    ConstantActionAgent,
    RecordingConnector,
    RestartingParallel,
    Toy,
    ToyParallel,
)

ONES = spaces.Box(1, 1, (3,), np.float32)


class Doubling(FeaturesExtractor):
    output_dim = 3

    def preprocess(self, observations):
        return np.asarray(observations) * 2

    def forward(self, observations):
        return observations


def evaluate(environments, agent=None, **kwargs):
    agent = agent or ConstantActionAgent()
    return agent.evaluate(evaluation_environments=environments, n_eval_episodes=4, **kwargs)


def test_gym_environments_are_evaluated_together_and_closed():
    environments = [Toy(), Toy(episode_length=3)]

    mean_reward, std_reward = evaluate(environments)

    assert 3.0 < mean_reward < 5.0
    assert std_reward > 0
    assert all(environment.closed for environment in environments)


def test_given_environments_can_be_kept_open_for_further_evaluations():
    environments = [Toy(), Toy(episode_length=3)]

    first = evaluate(environments, close_environments=False)
    second = evaluate(environments, close_environments=False)

    assert first == second
    assert not any(environment.closed for environment in environments)


def test_environments_created_by_factories_are_closed_even_if_the_given_environments_are_kept_open(monkeypatch):
    processes = []

    def recording_environment_process(environment_function):
        processes.append(EnvironmentProcess(environment_function))
        return processes[-1]

    monkeypatch.setattr(base_agent, "EnvironmentProcess", recording_environment_process)
    evaluate([(Toy(), Toy)], close_environments=False)

    assert processes and all(process.closed and not process.process.is_alive() for process in processes)


def test_vec_envs_are_evaluated_in_their_own_threads():
    mean_reward, std_reward = evaluate([DummyVecEnv([Toy, Toy]), DummyVecEnv([Toy])])
    assert (mean_reward, std_reward) == (5.0, 0.0)


def two_toys():
    return [Toy(), Toy()]


def toy_vec_env():
    return DummyVecEnv([Toy])


@pytest.mark.parametrize("factory", [Toy, two_toys, toy_vec_env], ids=["gym-env", "list-of-gym-envs", "vec-env"])
def test_environment_factories_are_instantiated(factory):
    mean_reward, std_reward = evaluate([(Toy(), factory), (Toy(), factory)])
    assert (mean_reward, std_reward) == (5.0, 0.0)


def test_pettingzoo_environments_count_each_agent_episode():
    assert evaluate([ToyParallel()]) == (5.0, 0.0)


class EpisodeRecorder(pettingzoo.utils.BaseParallelWrapper):
    """Records the return of every agent episode the wrapped environment completes."""

    def __init__(self, env):
        super().__init__(env)
        self.returns, self.running = [], {}

    def reset(self, seed=None, options=None):
        self.running = {}
        return self.env.reset(seed=seed, options=options)

    def step(self, actions):
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        for agent, reward in rewards.items():
            self.running[agent] = self.running.get(agent, 0.0) + reward
            if terminations[agent] or truncations[agent]:
                self.returns.append(self.running.pop(agent))
        return observations, rewards, terminations, truncations, infos


@pytest.mark.parametrize(
    "lengths",
    [
        pytest.param((3, 4), id="restarting-agents"),
        pytest.param((1, 4), id="restarting-agents-with-one-step-episodes"),
    ],
)
def test_pettingzoo_self_restarting_agents_count_every_episode(lengths):
    environment = EpisodeRecorder(RestartingParallel(lengths=lengths, returns=(1.0, 3.0)))

    mean_reward, std_reward = evaluate([environment])

    # Each of the two agents contributes 2 of the 4 episodes, also one-step episodes after a restart.
    assert (mean_reward, std_reward) == (pytest.approx(2.0), pytest.approx(1.0))


def test_unsupported_environment_types_are_rejected():
    with pytest.raises(TypeError, match="not supported"):
        evaluate(["not an environment"])


def test_deterministic_flag_is_passed_to_the_agent():
    agent = ConstantActionAgent()
    evaluate([Toy()], agent=agent, deterministic=True)
    assert agent.deterministic_flags == {True}


def test_features_extractor_preprocesses_observations_before_choosing_actions():
    agent = ConstantActionAgent(features_extractor=Doubling())
    evaluate([Toy(observation_space=ONES)], agent=agent)
    assert all(np.array_equal(observation, [2, 2, 2]) for observation in agent.observations)


def test_evaluation_episode_rewards_are_logged_to_the_connector():
    connector = RecordingConnector()
    evaluate([Toy()], connector=connector, logging_frequency=1)

    logged = connector.value_sequences_to_log["Evaluation - Episode reward"]
    assert logged
    assert all(value == 5.0 for _, value in logged)


# --- Environment factories in processes of their own -------------------------------------------------------------


class ProcessCheckingToy(Toy):
    """Reward 1 per step only when stepped outside the process which created the factory."""

    def __init__(self, factory_process_id: int):
        super().__init__()
        self.factory_process_id = factory_process_id

    def step(self, action):
        observation, _, terminated, truncated, info = super().step(action)
        return observation, float(os.getpid() != self.factory_process_id), terminated, truncated, info


def process_checking_toys(count: int, factory_process_id: int):
    return [ProcessCheckingToy(factory_process_id) for _ in range(count)]


def failing_factory():
    raise ValueError("no game")


@pytest.mark.parametrize(
    "factory",
    [
        partial(ProcessCheckingToy, os.getpid()),
        partial(process_checking_toys, 2, os.getpid()),
    ],
    ids=["gym-env", "list-of-gym-envs"],
)
def test_the_environments_of_factories_are_stepped_in_processes_of_their_own(factory):
    mean_reward, std_reward = evaluate([(Toy(), factory), (Toy(), factory)])
    assert (mean_reward, std_reward) == (5.0, 0.0)


def test_environment_process_reports_the_failure_of_its_environment():
    with pytest.raises(RuntimeError, match="no game"):
        EnvironmentProcess(failing_factory)


def test_environment_process_ends_when_closed():
    environment = EnvironmentProcess(partial(process_checking_toys, 2, os.getpid()))

    assert environment.num_envs == 2
    assert environment.get_attr("episode_length") == [5, 5]
    environment.close()

    assert not environment.process.is_alive()
