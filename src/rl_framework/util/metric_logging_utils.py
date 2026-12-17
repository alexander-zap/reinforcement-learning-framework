import math
from collections import Counter
from typing import Any, Dict, List

import numpy as np

# Info key prefix of a step metric: "step_metric_<name>" (see MetricAggregator)
STEP_METRIC_INFO_PREFIX = "step_metric_"
# Info key of an episode's last step with the summaries of the episode's step metrics, by metric name, which replace
#   the step metrics of all its steps (see `rl_framework.util.step_metric_summary`)
STEP_METRIC_SUMMARY_INFO_KEY = "episode_step_metric_summaries"


def summarize_values(values: List[float]) -> tuple:
    """Summary of a batch of values, as merged by `RunningStatistics.merge_summary`.
    Returns: (count, mean, sum of squared deviations from the mean, minimum, maximum)."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    return values.size, float(mean), float(((values - mean) ** 2).sum()), float(values.min()), float(values.max())


class RunningStatistics:
    """Count, mean, (population) standard deviation, minimum and maximum of values merged in batches, without storing
    the values."""

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.sum_squared_deviations = 0.0
        self.min = math.inf
        self.max = -math.inf

    def merge(self, values: List[float]) -> None:
        self.merge_summary(*summarize_values(values))

    def merge_summary(
        self, count: int, mean: float, sum_squared_deviations: float, minimum: float, maximum: float
    ) -> None:
        """Merge a batch of values given by its summary (see `summarize_values`): the same result as merging the
        values."""
        delta = mean - self.mean
        total_count = self.count + count
        self.sum_squared_deviations += sum_squared_deviations + delta**2 * self.count * count / total_count
        self.mean += delta * count / total_count
        self.count = total_count
        self.min = float(np.minimum(self.min, minimum))
        self.max = float(np.maximum(self.max, maximum))

    @property
    def std(self) -> float:
        return math.sqrt(self.sum_squared_deviations / self.count)


class MetricAggregator:
    """
    An object that aggregates metrics over all episodes finished since the last log, from environment step feedback
        (observations, actions, rewards, terminations, truncations, infos):
        - histogram of performed actions
        - episode rewards
        - mean of any tracked metric (provided as "step_metric_<name>" in the info dict at each step, or as one
          summary per episode in the info dict of its last step, see `rl_framework.util.step_metric_summary`)
        - reason of episode end (provided as "episode_end_reason" in the info dict on terminated step)
        - share of dummy steps among all steps (provided as "dummy_step" in the info dict, e.g., the steps of PettingZoo
          agents which left before the others), once a dummy step occurred

    Episodes running at the same time (one per agent index, e.g., per environment of a vectorized environment) are
    tracked separately until they end. Finished episodes are pooled; discarded ones are dropped.
    """

    def __init__(self, connector, aggregate_distributions=False):
        self.connector = connector
        self.aggregate_distributions = aggregate_distributions

        # Running episodes, by agent index
        self.running_episode_reward: Dict[int, float] = {}
        # NOTE: Even though officially actions can be Any, for logging we assume they are int or float
        self.running_episode_actions: Dict[int, List[Any]] = {}
        self.running_episode_step_metrics: Dict[int, Dict[str, List[float]]] = {}

        # Finished episodes since the last log (step metrics as statistics, not values, to bound memory)
        self.episode_rewards: List[float] = []
        self.episode_end_reasons: Counter = Counter()
        self.step_metric_statistics: Dict[str, RunningStatistics] = {}

        # Finished episodes since the last log, raw values only for distributions
        self.distribution_actions: List[Any] = []
        self.distribution_step_metric_values: Dict[str, List[float]] = {}

        # Every episode end reason seen so far, logged with share 0 when absent since the last log
        self.seen_end_reasons: set = set()

        # Steps (of all agent indices) and dummy steps since the last log; logged once a dummy step occurred
        self.step_count = 0
        self.dummy_step_count = 0
        self.seen_dummy_steps = False

        # The step metric keys of the last info dict's (ordered) keys, as (key, metric name) pairs: consecutive info
        # dicts usually have the same keys, so their keys are scanned for the prefix only when they change
        self._cached_info_keys: tuple = ()
        self._cached_step_metric_keys: List[tuple] = []

    def aggregate_step(self, observations, actions, rewards, dones, infos, index_offset: int = 0):
        """
        This method will be called by the model after each call to `env.step()`.

        Args:
            index_offset: Offset of the agent indices, for steps of different environments into the same aggregator.
        """
        for index, info in enumerate(infos):
            self._aggregate_agent_step(
                index_offset + index,
                actions[index] if self.aggregate_distributions else None,
                rewards[index],
                dones[index],
                info,
            )

    def aggregate_episode(self, actions, rewards, dones, infos: Dict[int, List[dict]], transition_count: int):
        """
        Aggregate a packed episode of a single environment (agent index 0), with exactly the result of calling
        `aggregate_step` for each of its transitions in order, but without slicing every field per transition.

        Args:
            actions, rewards, dones: Arrays with one row per transition.
            infos: The info list (of the single environment) by transition index; transitions without one have no
                info.
            transition_count: Number of transitions.
        """
        for transition_index in range(transition_count):
            transition_infos = infos.get(transition_index)
            self._aggregate_agent_step(
                0,
                actions[transition_index] if self.aggregate_distributions else None,
                rewards[transition_index],
                dones[transition_index],
                transition_infos[0] if transition_infos else {},
            )

    def _aggregate_agent_step(self, agent_index: int, action, reward, done, info: dict) -> None:
        self.step_count += 1
        if info.get("dummy_step", False):
            self.dummy_step_count += 1
            self.seen_dummy_steps = True

        running_reward = self.running_episode_reward.get(agent_index, 0.0)
        self.running_episode_reward[agent_index] = running_reward + reward

        if self.aggregate_distributions:
            self.running_episode_actions.setdefault(agent_index, []).append(action)

        step_metrics = self.running_episode_step_metrics.setdefault(agent_index, {})
        for key, metric_name in self._get_step_metric_keys(info):
            values = step_metrics.get(metric_name)
            if values is None:
                values = step_metrics[metric_name] = []
            values.append(float(info[key]))
        if done:
            self._finish_episode(agent_index, info)

    def _get_step_metric_keys(self, info: dict) -> List[tuple]:
        """The (key, metric name) pairs of the info dict's step metrics, in the info dict's key order."""
        keys = tuple(info)
        if keys != self._cached_info_keys:
            self._cached_info_keys = keys
            self._cached_step_metric_keys = [
                (key, key[len(STEP_METRIC_INFO_PREFIX) :]) for key in keys if key.startswith(STEP_METRIC_INFO_PREFIX)
            ]
        return self._cached_step_metric_keys

    def _finish_episode(self, agent_index: int, info: dict) -> None:
        running_episode_reward = self.running_episode_reward.pop(agent_index)
        actions = self.running_episode_actions.pop(agent_index, [])
        step_metrics = self.running_episode_step_metrics.pop(agent_index, {})
        if info.get("discard", False):
            return

        self.episode_rewards.append(running_episode_reward)

        # STEP METRICS
        summaries = info.get(STEP_METRIC_SUMMARY_INFO_KEY, {})
        if both := step_metrics.keys() & summaries.keys():
            raise ValueError(f"Step metrics reported both per step and as episode summary: {sorted(both)}")
        for metric_name, summary in summaries.items():
            if metric_name not in self.step_metric_statistics:
                self.step_metric_statistics[metric_name] = RunningStatistics()
            self.step_metric_statistics[metric_name].merge_summary(*summary)
        for metric_name, values in step_metrics.items():
            if metric_name not in self.step_metric_statistics:
                self.step_metric_statistics[metric_name] = RunningStatistics()
            self.step_metric_statistics[metric_name].merge(values)
            if self.aggregate_distributions:
                self.distribution_step_metric_values.setdefault(metric_name, []).extend(values)

        if self.aggregate_distributions:
            self.distribution_actions.extend(actions)
        if (end_reason := info.get("episode_end_reason", None)) is not None:
            self.episode_end_reasons[end_reason] += 1
            self.seen_end_reasons.add(end_reason)

    def log_and_clear_aggregated_metrics(self, num_timesteps, log_distributions=False, metric_name_prefix=""):
        """Log the metrics of the episodes finished since the last log, then clear them.
        Running episodes are kept, they belong to the next log."""
        # No recorded (non-discarded) episode since the last log: nothing to average
        if self.episode_rewards:
            self.connector.log_value_with_timestep(
                num_timesteps, np.mean(self.episode_rewards), f"{metric_name_prefix}Episode reward"
            )
        # Log other tracked step metrics
        for metric_name, statistics in self.step_metric_statistics.items():
            if statistics.count:
                self.connector.log_value_with_timestep(
                    num_timesteps,
                    statistics.mean,
                    value_name=f"Mean - {metric_name}",
                    title_name=f"{metric_name_prefix}{metric_name}",
                )
                self.connector.log_value_with_timestep(
                    num_timesteps,
                    statistics.std,
                    value_name=f"Std - {metric_name}",
                    title_name=f"{metric_name_prefix}{metric_name}",
                )
                self.connector.log_value_with_timestep(
                    num_timesteps,
                    statistics.max,
                    value_name=f"Max - {metric_name}",
                    title_name=f"{metric_name_prefix}{metric_name}",
                )
                self.connector.log_value_with_timestep(
                    num_timesteps,
                    statistics.min,
                    value_name=f"Min - {metric_name}",
                    title_name=f"{metric_name_prefix}{metric_name}",
                )

        if self.episode_end_reasons:
            episode_count = sum(self.episode_end_reasons.values())
            # Absent reasons are logged as 0, so that averaging over the series does not overstate rare reasons
            for reason in self.seen_end_reasons:
                self.connector.log_value_with_timestep(
                    num_timesteps,
                    self.episode_end_reasons[reason] / episode_count,
                    value_name=f"Episode end reason - {reason}",
                    title_name=f"{metric_name_prefix}Episode end reasons",
                )

        if self.seen_dummy_steps and self.step_count:
            self.connector.log_value_with_timestep(
                num_timesteps, self.dummy_step_count / self.step_count, f"{metric_name_prefix}Dummy step share"
            )

        if log_distributions:
            # Log action distribution
            if self.distribution_actions:
                if isinstance(self.distribution_actions[0], np.ndarray):
                    for action_index, action_sequence in enumerate(zip(*self.distribution_actions)):
                        self.connector.log_histogram_with_timestep(
                            num_timesteps,
                            np.array(action_sequence),
                            f"{metric_name_prefix}Action distribution - action dim {action_index}",
                        )
                else:
                    self.connector.log_histogram_with_timestep(
                        num_timesteps,
                        np.array(self.distribution_actions),
                        f"{metric_name_prefix}Action distribution",
                    )

            # Log other tracked step metric distributions
            for metric_name, values in self.distribution_step_metric_values.items():
                if values:
                    self.connector.log_histogram_with_timestep(
                        num_timesteps,
                        np.array(values),
                        f"{metric_name_prefix}Distribution - {metric_name}",
                    )

        self.episode_rewards = []
        self.episode_end_reasons = Counter()
        self.step_count = 0
        self.dummy_step_count = 0
        self.step_metric_statistics = {}
        self.distribution_actions = []
        self.distribution_step_metric_values = {}
