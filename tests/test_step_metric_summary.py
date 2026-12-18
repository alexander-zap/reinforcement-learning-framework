"""Step metrics summarized per episode give exactly the aggregator's statistics and logs of per-step step metrics."""

import gymnasium as gym
import numpy as np
import pettingzoo
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from rl_framework.util import DummyConnector, MetricAggregator
from rl_framework.util.metric_logging_utils import (
    STEP_METRIC_SUMMARY_INFO_KEY,
    RunningStatistics,
    summarize_values,
)
from rl_framework.util.step_metric_summary import (
    StepMetricCollector,
    StepMetricSummaryEnvironmentFunction,
    StepMetricSummaryGymWrapper,
    StepMetricSummaryVecEnvWrapper,
    wrap_environment_with_step_metric_summary,
)


class LoggedValues(DummyConnector):
    def __init__(self):
        super().__init__()
        self.scalars = []

    def log_value_with_timestep(self, timestep, value_scalar, value_name, title_name=None):
        # Exact values, in log order
        self.scalars.append((timestep, title_name, value_name, value_scalar))


def statistics_of(aggregator: MetricAggregator) -> dict:
    return {
        name: (s.count, s.mean, s.sum_squared_deviations, s.min, s.max)
        for name, s in aggregator.step_metric_statistics.items()
    }


def random_steps(seed: int, n_envs: int, n_steps: int):
    """Steps of `n_envs` environments: metric "a" on every step, "b" on some, "c" only in some episodes; episodes of
    random length; some discarded."""
    rng = np.random.default_rng(seed)
    for _ in range(n_steps):
        dones = rng.random(n_envs) < 0.1
        infos = []
        for index in range(n_envs):
            info = {"step_metric_a": rng.normal() * 1e3, "other": 1}
            if rng.random() < 0.5:
                info["step_metric_b"] = np.float32(rng.random())
            if index == 0:
                info["step_metric_c"] = int(rng.integers(0, 10))
            if dones[index]:
                info["episode_end_reason"] = "SUCCESS" if rng.random() < 0.5 else "TIMEOUT"
                if rng.random() < 0.2:
                    info["discard"] = True
            infos.append(info)
        yield rng.random(n_envs), dones, infos


class ReplayVecEnv(VecEnv):
    """Returns the given steps (rewards, dones, infos), one per `step`."""

    def __init__(self, steps, n_envs: int):
        super().__init__(n_envs, gym.spaces.Box(-1, 1, (1,)), gym.spaces.Discrete(2))
        self.steps = iter(steps)

    def reset(self):
        return np.zeros((self.num_envs, 1), dtype=np.float32)

    def step_async(self, actions):
        pass

    def step_wait(self):
        rewards, dones, infos = next(self.steps)
        return np.zeros((self.num_envs, 1), dtype=np.float32), rewards, dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


def replay_wrapped(steps, n_envs: int) -> StepMetricSummaryVecEnvWrapper:
    """The steps from a wrapped VecEnv."""
    wrapped = StepMetricSummaryVecEnvWrapper(ReplayVecEnv(steps, n_envs))
    wrapped.reset()
    return wrapped


@pytest.mark.parametrize("seed", range(5))
def test_summaries_give_exactly_the_statistics_and_logs_of_step_values(seed):
    n_envs = 3
    plain_connector, summarized_connector = LoggedValues(), LoggedValues()
    plain = MetricAggregator(connector=plain_connector)
    summarized = MetricAggregator(connector=summarized_connector)
    steps = list(random_steps(seed, n_envs, 2000))
    wrapped = replay_wrapped(steps, n_envs)

    for step, (rewards, dones, infos) in enumerate(steps):
        plain.aggregate_step(None, [0] * n_envs, rewards, dones, infos)
        _, _, _, passed_infos = wrapped.step(np.zeros(n_envs, dtype=int))
        assert not any(key.startswith("step_metric_") for info in passed_infos for key in info)
        summarized.aggregate_step(None, [0] * n_envs, rewards, dones, passed_infos)

        assert statistics_of(summarized) == statistics_of(plain)
        if step % 97 == 96:
            plain.log_and_clear_aggregated_metrics(step)
            summarized.log_and_clear_aggregated_metrics(step)

    assert summarized_connector.scalars == plain_connector.scalars
    assert any(title == "a" for _, title, _, _ in plain_connector.scalars)


def test_summaries_in_packed_episodes_give_the_statistics_of_step_values():
    """Async path: an episode of one environment, aggregated at once (`aggregate_episode`)."""
    rng = np.random.default_rng(0)
    n = 50
    infos = [{"step_metric_a": rng.normal(), "step_metric_b": rng.normal()} for _ in range(n)]
    infos[-1]["episode_end_reason"] = "SUCCESS"
    dones = np.zeros(n, dtype=bool)
    dones[-1] = True
    rewards, actions = rng.random(n), np.zeros(n)

    plain = MetricAggregator(connector=DummyConnector())
    plain.aggregate_episode(actions, rewards, dones, {i: [info] for i, info in enumerate(infos)}, n)

    wrapped = replay_wrapped([(rewards[i : i + 1], dones[i : i + 1], [infos[i]]) for i in range(n)], 1)
    passed_infos = [wrapped.step(np.zeros(1, dtype=int))[3][0] for _ in range(n)]
    # Sparse, as sent by async workers: transitions without info have none
    packed = {i: [info] for i, info in enumerate(passed_infos) if info}
    assert list(packed) == [n - 1]
    summarized = MetricAggregator(connector=DummyConnector())
    summarized.aggregate_episode(actions, rewards, dones, packed, n)

    assert statistics_of(summarized) == statistics_of(plain)
    assert summarized.episode_rewards == plain.episode_rewards
    assert summarized.episode_end_reasons == plain.episode_end_reasons


def test_merge_summary_equals_merge():
    rng = np.random.default_rng(1)
    by_values, by_summaries = RunningStatistics(), RunningStatistics()
    for _ in range(100):
        values = list(rng.normal(size=int(rng.integers(1, 30))) * 100)
        by_values.merge(values)
        by_summaries.merge_summary(*summarize_values(values))
    assert (by_summaries.count, by_summaries.mean, by_summaries.sum_squared_deviations) == (
        by_values.count,
        by_values.mean,
        by_values.sum_squared_deviations,
    )
    assert (by_summaries.min, by_summaries.max, by_summaries.std) == (by_values.min, by_values.max, by_values.std)


class MetricEnv(gym.Env):
    """Episodes of random length with random step metrics."""

    observation_space = gym.spaces.Box(-1, 1, (1,))
    action_space = gym.spaces.Discrete(2)

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.remaining = 0

    def reset(self, seed=None, options=None):
        self.remaining = int(self.rng.integers(1, 20))
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.remaining -= 1
        info = {"step_metric_speed": float(self.rng.normal()), "step_metric_gap": float(self.rng.random())}
        if self.remaining == 0:
            info["episode_end_reason"] = "SUCCESS"
        truncated = self.remaining == 0 and self.rng.random() < 0.5
        return (
            np.zeros(1, dtype=np.float32),
            float(self.rng.random()),
            self.remaining == 0 and not truncated,
            truncated,
            info,
        )


def run(vec_env, n_steps=500) -> MetricAggregator:
    connector = LoggedValues()
    aggregator = MetricAggregator(connector=connector)
    vec_env.reset()
    for step in range(n_steps):
        observations, rewards, dones, infos = vec_env.step(np.zeros(vec_env.num_envs, dtype=int))
        aggregator.aggregate_step(observations, [0] * vec_env.num_envs, rewards, dones, infos)
        if step % 50 == 49:
            aggregator.log_and_clear_aggregated_metrics(step)
    return connector.scalars


def test_vec_env_wrapper_logs_the_same():
    plain = run(DummyVecEnv([lambda i=i: MetricEnv(i) for i in range(3)]))
    summarized = run(StepMetricSummaryVecEnvWrapper(DummyVecEnv([lambda i=i: MetricEnv(i) for i in range(3)])))
    assert summarized == plain and plain


def test_gym_wrapper_logs_the_same():
    plain = run(DummyVecEnv([lambda i=i: MetricEnv(i) for i in range(3)]))
    summarized = run(DummyVecEnv([lambda i=i: StepMetricSummaryGymWrapper(MetricEnv(i)) for i in range(3)]))
    assert summarized == plain and plain


def test_wrapped_vec_env_passes_reset_infos_through():
    wrapped = StepMetricSummaryVecEnvWrapper(DummyVecEnv([lambda: MetricEnv(0)]))
    reset_infos = wrapped.reset_infos
    wrapped.reset()
    assert wrapped.reset_infos is reset_infos
    assert wrapped.reset_infos == wrapped.venv.reset_infos


def test_summary_only_on_done_step_and_only_with_metrics():
    not_done, done = np.array([False]), np.array([True])
    wrapped = replay_wrapped(
        [
            (np.zeros(1), not_done, [{"step_metric_a": 1.0}]),
            (np.zeros(1), done, [{"episode_end_reason": "SUCCESS"}]),
            # The next episode starts empty; without metrics there is no summary
            (np.zeros(1), done, [{}]),
        ],
        1,
    )
    infos = [wrapped.step(np.zeros(1, dtype=int))[3][0] for _ in range(3)]
    assert infos == [
        {},
        {"episode_end_reason": "SUCCESS", STEP_METRIC_SUMMARY_INFO_KEY: {"a": (1, 1.0, 0.0, 1.0, 1.0)}},
        {},
    ]


def test_collector_records_and_removes_step_metrics():
    collector = StepMetricCollector(2)
    info = {"step_metric_a": np.float32(1.5), "other": 1}
    assert collector.record_and_remove_step_metrics(1, info) == {"other": 1}
    assert collector.record_and_remove_step_metrics(1, {"step_metric_a": 2.5}) == {}
    # The given info dict is not modified
    assert info == {"step_metric_a": np.float32(1.5), "other": 1}
    assert collector.pop_episode_summaries(0) == {}
    assert collector.pop_episode_summaries(1) == {"a": summarize_values([1.5, 2.5])}
    assert collector.pop_episode_summaries(1) == {}


def test_pettingzoo_environments_are_not_wrapped_directly():
    class MinimalParallelEnv(pettingzoo.ParallelEnv):
        possible_agents = ["a"]

    with pytest.raises(TypeError, match="not supported"):
        wrap_environment_with_step_metric_summary(MinimalParallelEnv())


def test_wrap_environment_types():
    assert isinstance(wrap_environment_with_step_metric_summary(MetricEnv(0)), StepMetricSummaryGymWrapper)
    vec_env = DummyVecEnv([lambda: MetricEnv(0)])
    assert isinstance(wrap_environment_with_step_metric_summary(vec_env), StepMetricSummaryVecEnvWrapper)

    stub = MetricEnv(0)
    stub_out, env_func = wrap_environment_with_step_metric_summary((stub, lambda: [MetricEnv(1), MetricEnv(2)]))
    assert stub_out is stub and isinstance(env_func, StepMetricSummaryEnvironmentFunction)
    assert all(isinstance(env, StepMetricSummaryGymWrapper) for env in env_func())

    _, vec_env_func = wrap_environment_with_step_metric_summary((stub, lambda: DummyVecEnv([lambda: MetricEnv(0)])))
    assert isinstance(vec_env_func(), StepMetricSummaryVecEnvWrapper)


def test_metric_reported_both_per_step_and_summarized_is_an_error():
    aggregator = MetricAggregator(connector=DummyConnector())
    aggregator.aggregate_step(None, [0], np.array([1.0]), np.array([False]), [{"step_metric_a": 1.0}])
    with pytest.raises(ValueError, match="both per step and as episode summary"):
        aggregator.aggregate_step(
            None,
            [0],
            np.array([1.0]),
            np.array([True]),
            [{STEP_METRIC_SUMMARY_INFO_KEY: {"a": (1, 2.0, 0.0, 2.0, 2.0)}}],
        )


def test_different_metrics_per_step_and_summarized_are_each_counted_once():
    aggregator = MetricAggregator(connector=DummyConnector())
    aggregator.aggregate_step(None, [0], np.array([1.0]), np.array([False]), [{"step_metric_a": 1.0}])
    aggregator.aggregate_step(
        None, [0], np.array([1.0]), np.array([True]), [{STEP_METRIC_SUMMARY_INFO_KEY: {"b": (1, 2.0, 0.0, 2.0, 2.0)}}]
    )
    assert statistics_of(aggregator) == {"a": (1, 1.0, 0.0, 1.0, 1.0), "b": (1, 2.0, 0.0, 2.0, 2.0)}


def test_an_existing_summary_is_not_overwritten():
    info = {"step_metric_a": 1.0, STEP_METRIC_SUMMARY_INFO_KEY: {"b": (1, 2.0, 0.0, 2.0, 2.0)}}
    wrapped = replay_wrapped([(np.zeros(1), np.array([True]), [info])], 1)
    with pytest.raises(ValueError, match="summarized twice"):
        wrapped.step(np.zeros(1, dtype=int))


def test_wrapper_does_not_modify_the_info_dicts_of_the_environment():
    info = {"step_metric_a": 1.0, "other": 1}
    wrapped = replay_wrapped([(np.zeros(1), np.array([True]), [info])], 1)
    assert wrapped.step(np.zeros(1, dtype=int))[3][0] == {
        "other": 1,
        STEP_METRIC_SUMMARY_INFO_KEY: {"a": (1, 1.0, 0.0, 1.0, 1.0)},
    }
    assert info == {"step_metric_a": 1.0, "other": 1}
