"""ImitationAgent with every supported imitation algorithm: training, connector callbacks, saving/loading and ONNX."""

import logging
from pathlib import Path

import gymnasium as gym
import numpy as np
import onnx
import onnxruntime
import pytest
import torch as th
from imitation.algorithms.adversarial.airl import AIRL
from imitation.algorithms.adversarial.gail import GAIL
from imitation.algorithms.bc import BC
from imitation.algorithms.density import DensityAlgorithm
from imitation.algorithms.sqil import SQIL
from imitation.data.types import TrajectoryWithRew
from imitation.rewards.reward_nets import BasicRewardNet
from imitation.util.networks import RunningNorm
from stable_baselines3 import PPO

from rl_framework.agent.imitation import (
    IMITATION_ALGORITHM_WRAPPER_REGISTRY,
    EpisodeSequence,
)
from rl_framework.agent.imitation.imitation.algorithms import BCAlgorithmWrapper
from rl_framework.agent.imitation.imitation.algorithms.reward_net import (
    FeaturesExtractorRewardNet,
)
from rl_framework.util import FeaturesExtractor, LoggingCallback, SavingCallback
from tests.toys import (
    BOX,
    InProcessImitationAgent,
    Linear,
    RecordingConnector,
    ToyParallel,
)

CARTPOLE_ROLLOUT = Path(__file__).parents[1] / "data" / "cartpole_rollout"
RL_ALGO_KWARGS = {"n_steps": 64, "batch_size": 64, "n_epochs": 1, "device": "cpu"}
ALGORITHM_PARAMETERS = {
    BC: {"batch_size": 32},
    GAIL: {"demo_batch_size": 64, "gen_replay_buffer_capacity": 64, "rl_algo_kwargs": RL_ALGO_KWARGS},
    AIRL: {"demo_batch_size": 64, "gen_replay_buffer_capacity": 64, "rl_algo_kwargs": RL_ALGO_KWARGS},
    DensityAlgorithm: {"rl_algo_kwargs": RL_ALGO_KWARGS},
    SQIL: {"rl_algo_type": "DQN", "policy_type": "DQNPolicy", "rl_algo_kwargs": {"learning_starts": 10}},
}


@pytest.fixture(scope="module")
def demonstrations():
    recorded = EpisodeSequence.from_dataset(str(CARTPOLE_ROLLOUT))
    return EpisodeSequence.from_episodes([recorded[index] for index in range(3)])


@pytest.fixture(scope="module")
def observations(demonstrations):
    return np.asarray(demonstrations[0].obs[:20], dtype=np.float32)


def make_agent(algorithm_class=BC, features_extractor=None, **parameters):
    return InProcessImitationAgent(
        algorithm_class, {**ALGORITHM_PARAMETERS[algorithm_class], **parameters}, features_extractor
    )


def train(agent, demonstrations, total_timesteps=256, **kwargs):
    agent.train(total_timesteps, demonstrations, training_environments=[gym.make("CartPole-v1")], **kwargs)
    return agent


def actions(agent, observations):
    return [agent.choose_action(observation, deterministic=True) for observation in observations]


# --- construction ---


def test_every_imitation_algorithm_has_a_wrapper():
    assert set(IMITATION_ALGORITHM_WRAPPER_REGISTRY) == {BC, GAIL, AIRL, DensityAlgorithm, SQIL}
    assert isinstance(make_agent(BC).algorithm_wrapper, BCAlgorithmWrapper)


def test_variable_horizon_is_allowed_by_default_and_rl_parameters_are_consumed():
    agent = make_agent(GAIL)

    assert agent.algorithm_parameters["allow_variable_horizon"] is True
    wrapper = agent.algorithm_wrapper
    assert wrapper.rl_algo_class is PPO
    assert wrapper.rl_algo_kwargs == RL_ALGO_KWARGS
    assert "rl_algo_kwargs" not in wrapper.algorithm_parameters


def test_untrained_agent_cannot_act_save_or_export(tmp_path, observations):
    agent = make_agent()
    with pytest.raises(ValueError, match="uninitialized agent"):
        agent.choose_action(observations[0])
    with pytest.raises(AttributeError, match="non-initialized"):
        agent.save_to_file(tmp_path / "agent.zip")
    with pytest.raises(ValueError, match="uninitialized agent"):
        agent.save_policy_as_onnx(tmp_path / "agent.onnx")


def test_training_requires_demonstrations():
    with pytest.raises(ValueError, match="No transitions"):
        make_agent().train(32, EpisodeSequence(), training_environments=[gym.make("CartPole-v1")])


def test_training_rejects_unsupported_environment_types(demonstrations):
    with pytest.raises(TypeError, match="unsupported type"):
        make_agent().train(32, demonstrations, training_environments=["not an environment"])


# --- training ---


@pytest.mark.parametrize("algorithm_class", [BC, GAIL, AIRL, DensityAlgorithm, SQIL])
def test_every_algorithm_trains_and_acts(demonstrations, observations, algorithm_class):
    agent = train(make_agent(algorithm_class), demonstrations)

    assert all(action in (0, 1) for action in actions(agent, observations))


def test_bc_logs_training_and_validation_metrics_to_the_connector(demonstrations):
    connector = RecordingConnector()
    agent = make_agent(log_interval=1, rollout_interval=2, rollout_episodes=1)

    train(
        agent, demonstrations, total_timesteps=32 * 4, connector=connector, validation_episode_sequence=demonstrations
    )

    logged = connector.value_sequences_to_log
    assert len(logged["training/loss"]) == 4
    assert len(logged["validation/loss"]) == 4
    assert [step for step, _ in logged["rollout/return_mean"]] == [64, 128]


def test_bc_validation_does_not_run_out_of_batches(demonstrations):
    one_episode = EpisodeSequence.from_episodes([demonstrations[0]])  # 500 transitions = 15 batches of 32
    connector = RecordingConnector()
    agent = make_agent(log_interval=1)

    train(
        agent,
        demonstrations,
        total_timesteps=32 * 20,
        connector=connector,
        validation_episode_sequence=one_episode,
    )

    # A validation loss for every logged batch: the 15 validation batches are reused after a new pass
    assert len(connector.value_sequences_to_log["validation/loss"]) == 20


def test_bc_validation_with_fewer_transitions_than_one_batch_is_rejected(demonstrations):
    episode = demonstrations[0]
    short_episode = TrajectoryWithRew(
        obs=episode.obs[:6], acts=episode.acts[:5], rews=episode.rews[:5], infos=None, terminal=True
    )

    with pytest.raises(ValueError, match="validation episodes do not fill one batch of batch_size 32"):
        train(make_agent(), demonstrations, validation_episode_sequence=EpisodeSequence.from_episodes([short_episode]))


@pytest.mark.parametrize("algorithm_class", [GAIL, AIRL, DensityAlgorithm, SQIL])
def test_environment_interacting_algorithms_log_episodes_to_the_connector(demonstrations, algorithm_class):
    connector = RecordingConnector()

    train(make_agent(algorithm_class), demonstrations, total_timesteps=256, connector=connector)

    assert connector.value_sequences_to_log["Episode reward"]


def test_callbacks_follow_callback_kwargs_like_the_sb3_agent():
    connector = RecordingConnector()
    configured = make_agent(
        callback_kwargs={
            "callback_saving_interval": 7,
            "callback_logging_interval": 3,
            "callback_log_distributions": True,
        }
    )

    saving, logging_ = configured.get_callbacks(connector)
    default_saving, default_logging = make_agent().get_callbacks(connector)

    assert isinstance(saving, SavingCallback) and saving.checkpoint_frequency == 7 and saving.agent is configured
    assert isinstance(logging_, LoggingCallback) and logging_.logging_frequency == 3 and logging_.log_distributions
    assert default_saving.checkpoint_frequency == 50000
    assert default_logging.logging_frequency == 1 and not default_logging.log_distributions


def test_callback_kwargs_configure_the_training_callbacks_and_do_not_reach_the_algorithm(demonstrations):
    agent = make_agent(GAIL, callback_kwargs={"callback_saving_interval": 64, "callback_logging_interval": 1000})
    default_connector, connector = RecordingConnector(), RecordingConnector()

    train(make_agent(GAIL), demonstrations, total_timesteps=256, connector=default_connector)
    train(agent, demonstrations, total_timesteps=256, connector=connector)

    assert "callback_kwargs" not in agent.algorithm_parameters
    assert default_connector.uploads == []  # default interval: 50000 steps
    assert connector.uploads
    assert default_connector.value_sequences_to_log["Episode reward"]
    assert "Episode reward" not in connector.value_sequences_to_log


def test_callback_kwargs_given_on_load_replace_the_callback_parameters(demonstrations, tmp_path):
    trained = train(make_agent(BC, callback_kwargs={"callback_saving_interval": 64}), demonstrations)
    trained.save_to_file(tmp_path / "agent.zip")

    trained.load_from_file(tmp_path / "agent.zip", {"callback_kwargs": {"callback_logging_interval": 5}})

    assert trained.callback_parameters == {"callback_logging_interval": 5}
    assert "callback_kwargs" not in trained.algorithm_parameters


@pytest.mark.parametrize("algorithm_class", [GAIL, DensityAlgorithm])
def test_training_again_logs_only_to_the_new_connector(demonstrations, algorithm_class):
    first, second = RecordingConnector(), RecordingConnector()
    agent = train(make_agent(algorithm_class), demonstrations, total_timesteps=256, connector=first)
    logged_by_first = len(first.value_sequences_to_log["Episode reward"])

    train(agent, demonstrations, total_timesteps=256, connector=second)

    assert len(first.value_sequences_to_log["Episode reward"]) == logged_by_first
    assert second.value_sequences_to_log["Episode reward"]


def test_training_on_pettingzoo_environment_shares_the_policy_between_agents():
    trajectory = TrajectoryWithRew(
        obs=np.zeros((65, 3), np.float32),
        acts=np.zeros(64, np.int64),
        infos=None,
        terminal=True,
        rews=np.zeros(64, np.float32),
    )
    agent = make_agent()

    agent.train(64, EpisodeSequence.from_episodes([trajectory]), training_environments=[ToyParallel()])

    assert agent.choose_action(BOX.sample()) in (0, 1)


def test_training_again_reuses_the_algorithm_with_new_demonstrations(demonstrations):
    agent = train(make_agent(), demonstrations, total_timesteps=32)
    algorithm = agent.algorithm

    train(agent, EpisodeSequence.from_episodes([demonstrations[0]]), total_timesteps=32)

    assert agent.algorithm is algorithm


def test_training_on_several_pettingzoo_environments_warns_and_uses_the_first(caplog):
    trajectory = TrajectoryWithRew(
        obs=np.zeros((65, 3), np.float32),
        acts=np.zeros(64, np.int64),
        infos=None,
        terminal=True,
        rews=np.zeros(64, np.float32),
    )

    with caplog.at_level(logging.WARNING):
        make_agent().train(
            64, EpisodeSequence.from_episodes([trajectory]), training_environments=[ToyParallel(), ToyParallel()]
        )

    assert "does not support training on multiple multi-agent environments" in caplog.text


def test_loading_a_save_of_another_algorithm_loads_only_the_policy(demonstrations, observations, tmp_path, caplog):
    agent = train(make_agent(BC), demonstrations)
    agent.save_to_file(tmp_path / "agent.zip")

    loaded = make_agent(DensityAlgorithm)
    with caplog.at_level(logging.WARNING):
        loaded.load_from_file(tmp_path / "agent.zip")

    assert "Only the policy will be loaded" in caplog.text
    assert actions(loaded, observations) == actions(agent, observations)


@pytest.mark.parametrize("algorithm_class", [GAIL, AIRL, DensityAlgorithm])
def test_environment_interacting_algorithms_train_with_features_extractor(demonstrations, algorithm_class):
    agent = train(make_agent(algorithm_class, features_extractor=Linear(input_dim=4)), demonstrations)
    assert agent.algorithm_policy.features_extractor.features_dim == Linear.output_dim


def extractor_weights(policy):
    return policy.features_extractor.features_extractor.layer.weight.detach().clone()


def save_trained_agent_with_features_extractor(tmp_path, demonstrations, algorithm_class, **parameters):
    agent = train(make_agent(algorithm_class, features_extractor=Linear(input_dim=4), **parameters), demonstrations)
    agent.save_to_file(tmp_path / "agent.zip")
    return agent, tmp_path / "agent.zip"


@pytest.mark.parametrize(
    "algorithm_class, new_parameters, applied",
    [
        (BC, {"batch_size": 16}, lambda agent: agent.algorithm.batch_size == 16),
        (
            GAIL,
            {"rl_algo_kwargs": {**RL_ALGO_KWARGS, "learning_rate": 1e-3}},
            lambda agent: agent.algorithm.gen_algo.learning_rate == 1e-3,
        ),
    ],
    ids=["BC", "GAIL"],
)
def test_loading_keeps_the_trained_features_extractor_and_applies_new_parameters(
    demonstrations, tmp_path, algorithm_class, new_parameters, applied
):
    saved_parameters = {**ALGORITHM_PARAMETERS[algorithm_class], "policy_kwargs": {"net_arch": [8]}}
    agent, path = save_trained_agent_with_features_extractor(
        tmp_path, demonstrations, algorithm_class, **saved_parameters
    )

    loaded = make_agent(algorithm_class, features_extractor=Linear(input_dim=4), **saved_parameters)
    loaded.load_from_file(path, {**saved_parameters, **new_parameters})

    th.testing.assert_close(extractor_weights(loaded.algorithm_policy), extractor_weights(agent.algorithm_policy))
    train(loaded, demonstrations, total_timesteps=64)
    assert applied(loaded)


@pytest.mark.parametrize(
    ("algorithm_class", "device_parameters"),
    [(BC, {"device": "cpu"}), (GAIL, {"rl_algo_kwargs": RL_ALGO_KWARGS})],
    ids=["BC", "GAIL"],
)
def test_loading_puts_the_policy_on_the_configured_device(demonstrations, tmp_path, algorithm_class, device_parameters):
    """The loaded policy is on the configured device (here the CPU), also when a GPU is available."""
    parameters = {**ALGORITHM_PARAMETERS[algorithm_class], **device_parameters}
    _, path = save_trained_agent_with_features_extractor(tmp_path, demonstrations, algorithm_class, **parameters)

    loaded = make_agent(algorithm_class, features_extractor=Linear(input_dim=4), **parameters)
    loaded.load_from_file(path, parameters)

    assert loaded.algorithm_policy.device == th.device("cpu")


@pytest.mark.parametrize("algorithm_class", [BC, GAIL])
def test_loading_rejects_another_network_architecture(demonstrations, tmp_path, algorithm_class):
    saved_parameters = {**ALGORITHM_PARAMETERS[algorithm_class], "policy_kwargs": {"net_arch": [8]}}
    _, path = save_trained_agent_with_features_extractor(tmp_path, demonstrations, algorithm_class, **saved_parameters)

    loaded = make_agent(algorithm_class, features_extractor=Linear(input_dim=4), **saved_parameters)
    with pytest.raises(
        ValueError, match=r"architecture cannot be changed: `net_arch`: stored \[8\], specified \[16\]$"
    ):
        loaded.load_from_file(path, {**saved_parameters, "policy_kwargs": {"net_arch": [16]}})


class Negated(Linear):
    """Features extractor with the same parameters as Linear, but other features (so loading its weights works)."""

    def forward(self, observations):
        return -super().forward(observations)


@pytest.mark.parametrize("algorithm_class", [BC, GAIL, AIRL, DensityAlgorithm, SQIL])
def test_loading_rejects_another_features_extractor_class_for_training_again(demonstrations, tmp_path, algorithm_class):
    _, path = save_trained_agent_with_features_extractor(tmp_path, demonstrations, algorithm_class)

    loaded = make_agent(algorithm_class, features_extractor=Negated(input_dim=4))
    with pytest.raises(
        ValueError,
        match=r"one of the loaded model: class: stored tests\.toys\.Linear, "
        r"specified tests\.test_imitation_agent\.Negated$",
    ):
        loaded.load_from_file(path)


@pytest.mark.parametrize(
    "algorithm_class, saved_extractor, loaded_extractor, message",
    [
        (BC, Linear(input_dim=4), None, "The loaded model has a features extractor, but the agent has none"),
        (BC, None, Linear(input_dim=4), "The loaded model has no features extractor, but the agent has one"),
        (GAIL, Linear(input_dim=4), None, "The loaded model has a features extractor, but the agent has none"),
        (GAIL, None, Linear(input_dim=4), "The loaded model has no features extractor, but the agent has one"),
    ],
    ids=["BC-agent-without", "BC-model-without", "GAIL-agent-without", "GAIL-model-without"],
)
def test_loading_rejects_a_missing_or_unexpected_features_extractor(
    demonstrations, tmp_path, algorithm_class, saved_extractor, loaded_extractor, message
):
    train(make_agent(algorithm_class, features_extractor=saved_extractor), demonstrations).save_to_file(
        tmp_path / "agent.zip"
    )

    loaded = make_agent(algorithm_class, features_extractor=loaded_extractor)
    with pytest.raises(ValueError, match=message):
        loaded.load_from_file(tmp_path / "agent.zip")


def test_bc_trains_with_features_extractor(demonstrations, observations, tmp_path):
    agent = train(make_agent(features_extractor=Linear(input_dim=4)), demonstrations)
    agent.save_to_file(tmp_path / "agent.zip")

    loaded = make_agent(features_extractor=Linear(input_dim=4))
    loaded.load_from_file(tmp_path / "agent.zip")

    assert actions(loaded, observations) == actions(agent, observations)
    assert loaded.algorithm_policy.features_extractor.features_dim == Linear.output_dim


# --- saving, loading and ONNX ---


def test_bc_save_and_load_round_trip_continues_training(demonstrations, observations, tmp_path):
    agent = train(make_agent(), demonstrations)
    agent.save_to_file(tmp_path / "agent.zip")
    assert (tmp_path / "agent.zip").exists()

    loaded = make_agent()
    loaded.load_from_file(tmp_path / "agent.zip")
    assert actions(loaded, observations) == actions(agent, observations)

    with pytest.raises(AttributeError, match="loaded model without re-training"):
        loaded.save_to_file(tmp_path / "again.zip")

    train(loaded, demonstrations, total_timesteps=32)
    loaded.save_to_file(tmp_path / "again.zip")


@pytest.mark.parametrize("algorithm_class", [DensityAlgorithm, SQIL])
def test_save_and_load_round_trip_keeps_the_policy(demonstrations, observations, tmp_path, algorithm_class):
    agent = train(make_agent(algorithm_class), demonstrations)
    agent.save_to_file(tmp_path / "agent.zip")

    loaded = make_agent(algorithm_class)
    loaded.load_from_file(tmp_path / "agent.zip")

    assert actions(loaded, observations) == actions(agent, observations)
    train(loaded, demonstrations, total_timesteps=64)


@pytest.mark.parametrize("algorithm_class", [GAIL, AIRL])
def test_adversarial_save_and_load_round_trip_keeps_the_policy_and_reward_net(
    demonstrations, observations, tmp_path, algorithm_class
):
    agent = train(make_agent(algorithm_class), demonstrations)
    agent.save_to_file(tmp_path / "agent.zip")

    loaded = make_agent(algorithm_class)
    loaded.load_from_file(tmp_path / "agent.zip")

    assert actions(loaded, observations) == actions(agent, observations)
    saved_reward_net = agent.algorithm._reward_net.state_dict()
    loaded_reward_net = loaded.algorithm_wrapper.loaded_parameters["reward_net"].state_dict()
    assert all(th.equal(saved_reward_net[name], loaded_reward_net[name]) for name in saved_reward_net)
    train(loaded, demonstrations, total_timesteps=64)


def test_load_with_new_parameters_updates_them(demonstrations, tmp_path):
    train(make_agent(), demonstrations).save_to_file(tmp_path / "agent.zip")

    loaded = make_agent()
    loaded.load_from_file(tmp_path / "agent.zip", algorithm_parameters={"batch_size": 16})

    assert loaded.algorithm_parameters["batch_size"] == 16


def test_policy_exports_to_onnx_like_the_sb3_agent_and_returns_the_agents_actions(
    demonstrations, observations, tmp_path
):
    agent = train(make_agent(), demonstrations)

    agent.save_policy_as_onnx(tmp_path / "policy.onnx")

    model = onnx.load(tmp_path / "policy.onnx")
    onnx.checker.check_model(model)
    assert [graph_input.name for graph_input in model.graph.input] == ["obs"]
    assert [graph_output.name for graph_output in model.graph.output] == ["action", "values", "log_prob"]
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    (onnx_actions,) = session.run(["action"], {"obs": observations})
    assert onnx_actions[:, 0].tolist() == actions(agent, observations)
    with pytest.raises(AssertionError, match=".onnx"):
        agent.save_policy_as_onnx(tmp_path / "policy.zip")


def test_q_learning_based_policy_exports_greedy_actions_and_q_values(demonstrations, tmp_path):
    agent = train(make_agent(SQIL), demonstrations)

    agent.save_policy_as_onnx(tmp_path / "policy.onnx")

    model = onnx.load(tmp_path / "policy.onnx")
    assert [graph_output.name for graph_output in model.graph.output] == ["action", "q_values"]


# --- features extractor in the reward network (discriminator) of GAIL and AIRL ---


def reward_net_extractor_weights(agent):
    return agent.algorithm._reward_net.features_extractor.layer.weight.detach().clone()


@pytest.mark.parametrize("algorithm_class", [GAIL, AIRL])
def test_adversarial_reward_net_trains_its_own_copy_of_the_features_extractor(demonstrations, algorithm_class):
    features_extractor = Linear(input_dim=4)
    initial_weights = features_extractor.layer.weight.detach().clone()
    agent = train(make_agent(algorithm_class, features_extractor=features_extractor), demonstrations)

    reward_net = agent.algorithm._reward_net
    assert isinstance(reward_net, FeaturesExtractorRewardNet)
    assert reward_net.features_extractor is not features_extractor
    assert reward_net.features_extractor is not agent.algorithm_policy.features_extractor.features_extractor
    assert not th.equal(reward_net_extractor_weights(agent), initial_weights)
    assert not th.equal(reward_net_extractor_weights(agent), extractor_weights(agent.algorithm_policy))


@pytest.mark.parametrize("algorithm_class", [GAIL, AIRL])
def test_adversarial_reward_net_features_extractor_is_saved_and_loaded(demonstrations, tmp_path, algorithm_class):
    agent, path = save_trained_agent_with_features_extractor(tmp_path, demonstrations, algorithm_class)

    loaded = make_agent(algorithm_class, features_extractor=Linear(input_dim=4))
    loaded.load_from_file(path)
    loaded_reward_net = loaded.algorithm_wrapper.loaded_parameters["reward_net"]

    th.testing.assert_close(loaded_reward_net.features_extractor.layer.weight, reward_net_extractor_weights(agent))
    train(loaded, demonstrations, total_timesteps=64)
    assert loaded.algorithm._reward_net is loaded_reward_net


def test_adversarial_loading_rejects_another_features_extractor_in_the_reward_net(demonstrations, tmp_path):
    agent, path = save_trained_agent_with_features_extractor(tmp_path, demonstrations, GAIL)
    # Only the reward network's features extractor differs (the policy's matches)
    agent.algorithm._reward_net.features_extractor = Negated(input_dim=4)
    agent.save_to_file(path)

    with pytest.raises(
        ValueError, match=r"class: stored tests\.test_imitation_agent\.Negated, specified tests\.toys\.Linear$"
    ):
        make_agent(GAIL, features_extractor=Linear(input_dim=4)).load_from_file(path)


def test_adversarial_loading_rejects_a_reward_net_without_the_features_extractor(demonstrations, tmp_path):
    agent, path = save_trained_agent_with_features_extractor(tmp_path, demonstrations, GAIL)
    cartpole = gym.make("CartPole-v1")
    # Only the reward network has no features extractor (the policy has one)
    agent.algorithm._reward_net = BasicRewardNet(
        cartpole.observation_space, cartpole.action_space, normalize_input_layer=RunningNorm
    )
    agent.save_to_file(path)

    with pytest.raises(ValueError, match="The loaded model has no features extractor, but the agent has one"):
        make_agent(GAIL, features_extractor=Linear(input_dim=4)).load_from_file(path)


class FirstTwoLinear(Linear):
    """Preprocesses CartPole's observations to their first two values, then a trainable linear layer."""

    preprocessed_observation_space = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)

    def __init__(self):
        super().__init__(input_dim=2)

    def preprocess(self, observations):
        return np.asarray(observations)[..., :2]


@pytest.mark.parametrize("algorithm_class", [GAIL, AIRL])
def test_adversarial_reward_net_applies_the_features_extractor_to_preprocessed_observations(
    demonstrations, algorithm_class
):
    agent = train(make_agent(algorithm_class, features_extractor=FirstTwoLinear()), demonstrations)

    assert agent.algorithm._reward_net.observation_space.shape == (2,)
    assert agent.algorithm._reward_net.features_extractor.layer.in_features == 2


def test_bc_loading_of_policies_saved_without_features_extractor_description_checks_only_its_presence(
    demonstrations, tmp_path, monkeypatch
):
    _, path = save_trained_agent_with_features_extractor(tmp_path, demonstrations, BC)
    load_saved_policy_variables = BCAlgorithmWrapper._load_saved_policy_variables

    def without_description(self, folder_path):
        saved_policy_variables = load_saved_policy_variables(self, folder_path)
        saved_policy_variables.pop("features_extractor")
        return saved_policy_variables

    # Policies saved before the description was saved
    monkeypatch.setattr(BCAlgorithmWrapper, "_load_saved_policy_variables", without_description)

    make_agent(BC, features_extractor=Negated(input_dim=4)).load_from_file(path)
    with pytest.raises(ValueError, match="The loaded policy has a features extractor, but the agent has none"):
        make_agent(BC).load_from_file(path)


class ImageConvolution(FeaturesExtractor):
    """Convolution over channel-first images (as SB3 passes images to the policy)."""

    output_dim = 4

    def __init__(self):
        super().__init__()
        self.convolution = th.nn.Conv2d(3, 4, kernel_size=8)

    def forward(self, observations):
        return self.convolution(observations).flatten(1)


def test_adversarial_reward_net_gets_channel_last_images_channel_first_like_the_policy():
    image_space = gym.spaces.Box(0, 255, (8, 8, 3), np.uint8)
    reward_net = FeaturesExtractorRewardNet(image_space, gym.spaces.Discrete(2), ImageConvolution())
    images = np.stack([image_space.sample() for _ in range(5)])

    state, _, next_state, _ = reward_net.preprocess(images, np.zeros(5), images, np.zeros(5))

    assert state.shape == next_state.shape == (5, 3, 8, 8)
    th.testing.assert_close(state, th.as_tensor(images).permute(0, 3, 1, 2).float() / 255)
    assert reward_net.predict(images, np.zeros(5), images, np.zeros(5)).shape == (5,)
