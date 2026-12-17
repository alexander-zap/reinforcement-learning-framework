"""
Step metrics summarized per episode where the environment steps.

Environments report step metrics as "step_metric_<name>" in the info dict of every step (see `MetricAggregator`). The
wrappers of this module take them out of the info dicts and put one summary per metric into the info dict of the
episode's last step instead (count, mean, sum of squared deviations, minimum, maximum; see `summarize_values`). The
aggregator merges these summaries with exactly the result of merging the values, so the logged Mean, Std, Max and Min
are the same. Wrapped where the environments step (in subprocesses or async workers), the info dicts which are sent
to the learner, and the learner's per-step bookkeeping, no longer grow with the step metrics.

Episodes are delimited as by the aggregator: an episode of a (sub-)environment ends with its done step. Resets
without a done step do not end an episode (the aggregator does not see them either).
Not applied when distributions are logged (`callback_log_distributions`): they need the values.
"""

from typing import Dict, List

import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper

from rl_framework.util.metric_logging_utils import (
    STEP_METRIC_INFO_PREFIX,
    STEP_METRIC_SUMMARY_INFO_KEY,
    summarize_values,
)
from rl_framework.util.types import Environment


class StepMetricCollector:
    """The step metric values of the running episodes of (sub-)environments, by index, summarized per episode."""

    def __init__(self, num_envs: int):
        self.episode_values: List[Dict[str, List[float]]] = [{} for _ in range(num_envs)]

    def record_and_remove_step_metrics(self, index: int, info: dict) -> dict:
        """Record the step metrics of a step of (sub-)environment `index` for its episode, and return the step's info
        dict without them (a new dict; the given one is not modified)."""
        info_without_step_metrics = {}
        for key, value in info.items():
            if key.startswith(STEP_METRIC_INFO_PREFIX):
                metric_name = key[len(STEP_METRIC_INFO_PREFIX) :]
                # float() as in MetricAggregator, so that the summary is computed from the same values
                self.episode_values[index].setdefault(metric_name, []).append(float(value))
            else:
                info_without_step_metrics[key] = value
        return info_without_step_metrics

    def pop_episode_summaries(self, index: int) -> Dict[str, tuple]:
        """The summaries of the step metrics of the episode of (sub-)environment `index`, by metric name (in the order
        of first occurrence, as the aggregator merges them; see `summarize_values`), and start its next episode."""
        summaries = {
            metric_name: summarize_values(values) for metric_name, values in self.episode_values[index].items()
        }
        self.episode_values[index] = {}
        return summaries


class StepMetricSummaryGymWrapper(gym.Wrapper):
    """Summarizes the step metrics of the environment's episodes, as `StepMetricSummaryVecEnvWrapper` does for each
    sub-environment (an episode ends with `terminated or truncated`)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._collector = StepMetricCollector(1)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = self._collector.record_and_remove_step_metrics(0, info)
        if terminated or truncated:
            summaries = self._collector.pop_episode_summaries(0)
            if summaries:
                if STEP_METRIC_SUMMARY_INFO_KEY in info:
                    raise ValueError("The info dict already has step metric summaries (step metrics summarized twice)")
                info[STEP_METRIC_SUMMARY_INFO_KEY] = summaries
        return observation, reward, terminated, truncated, info


class StepMetricSummaryVecEnvWrapper(VecEnvWrapper):
    """
    Summarizes the step metrics of each sub-environment's episodes (ending with its done flag).

    Where the information goes, per sub-environment `i` of a `step_wait()` result `(observations, rewards, dones,
    infos)`:
    - Every step: the returned `infos[i]` is a new dict without the "step_metric_<name>" entries; their values are
      kept in this wrapper (see `StepMetricCollector.record_and_remove_step_metrics`).
    - The done step (`dones[i]` true): the returned `infos[i]["episode_step_metric_summaries"]`
      (`STEP_METRIC_SUMMARY_INFO_KEY`) is `{name: (count, mean, sum of squared deviations, minimum, maximum)}` over
      the episode's steps.
    The returned `infos` reach the `MetricAggregator`, which merges the summaries when the episode ends
    (`_finish_episode`):
    - SB3: the algorithm passes them to the callbacks (`locals["infos"]`), and `LoggingCallback._on_step` aggregates
      them.
    - async-gym-agents: the worker that steps this VecEnv packs them into the episode it sends to the learner, and
      `LoggingCallback.process_episode` aggregates them.
    - Evaluation: `Agent.evaluate` aggregates them after each step.

    The `reset_infos` of the wrapped VecEnv are passed through (the same list object, updated in place).
    """

    def __init__(self, venv: VecEnv):
        super().__init__(venv)
        self._collector = StepMetricCollector(venv.num_envs)

    def reset(self):
        observations = self.venv.reset()
        # In place: callbacks may keep a reference to the list
        self.reset_infos[:] = self.venv.reset_infos
        return observations

    def step_wait(self):
        observations, rewards, dones, infos = self.venv.step_wait()
        self.reset_infos[:] = self.venv.reset_infos
        infos = [self._collector.record_and_remove_step_metrics(index, info) for index, info in enumerate(infos)]
        for index, done in enumerate(dones):
            if done:
                summaries = self._collector.pop_episode_summaries(index)
                if summaries:
                    if STEP_METRIC_SUMMARY_INFO_KEY in infos[index]:
                        raise ValueError(
                            "The info dict already has step metric summaries (step metrics summarized twice)"
                        )
                    infos[index][STEP_METRIC_SUMMARY_INFO_KEY] = summaries
        return observations, rewards, dones, infos


class StepMetricSummaryEnvironmentFunction:
    """
    Environment function of an EnvironmentFactory whose environments summarize their step metrics (picklable, e.g.,
    for subprocesses or async workers which create their environments).
    """

    def __init__(self, env_func):
        self.env_func = env_func

    def __call__(self):
        environment = self.env_func()
        if isinstance(environment, list):
            return [wrap_environment_with_step_metric_summary(env) for env in environment]
        return wrap_environment_with_step_metric_summary(environment)


def wrap_environment_with_step_metric_summary(environment: Environment) -> Environment:
    """
    Wrap an environment so that it reports its step metrics as one summary per episode (see the module docstring).

    - gym.Env and VecEnv: wrapped.
    - EnvironmentFactory (stub_environment, env_return_function): the environments the function creates (gym.Env,
      list of gym.Env or VecEnv), when they are created. The stub environment only defines the spaces.

    PettingZoo ParallelEnvs are not supported: their episodes are those of the slots of the vectorized environment
    (agents which leave early get dummy steps, see `PettingZooVectorEnv`), so wrap that one instead.
    """
    if isinstance(environment, gym.Env):
        return StepMetricSummaryGymWrapper(environment)
    if isinstance(environment, VecEnv):
        return StepMetricSummaryVecEnvWrapper(environment)
    if isinstance(environment, tuple):
        stub_environment, env_func = environment
        return stub_environment, StepMetricSummaryEnvironmentFunction(env_func)
    raise TypeError(f"Environment of type {type(environment).__name__} is not supported for summarizing step metrics.")
