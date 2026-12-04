"""record_video: simple frame recording and SB3 VecVideoRecorder + ffmpeg recording."""

import shutil
from types import SimpleNamespace

import imageio
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_framework.util import FeaturesExtractor, record_video, video_recording
from tests.toys import ConstantActionAgent, Toy, ToyParallel

FFMPEG_SUCCESS = SimpleNamespace(returncode=0, stderr="")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg executable")


def test_simple_recording_saves_whole_episodes_until_video_length_is_reached(tmp_path):
    file_path = tmp_path / "replay.gif"
    agent = ConstantActionAgent()

    record_video(agent, Toy(episode_length=3), file_path, video_length=5, sb3_replay=False)

    # Two episodes of (reset frame + 3 step frames).
    assert len(imageio.mimread(file_path)) == 8
    assert agent.observations


class Doubling(FeaturesExtractor):
    output_dim = 3

    def preprocess(self, observations):
        return np.asarray(observations) * 2

    def forward(self, observations):
        return observations


@pytest.mark.parametrize("sb3_replay", [False, True], ids=["simple", "sb3"])
def test_recording_preprocesses_observations_with_the_agents_features_extractor(tmp_path, monkeypatch, sb3_replay):
    monkeypatch.setattr(video_recording.subprocess, "run", lambda command, **kwargs: FFMPEG_SUCCESS)
    agent = ConstantActionAgent(features_extractor=Doubling())
    environment = Toy(observation_space=spaces.Box(1, 1, (3,), np.float32), episode_length=3)

    record_video(agent, environment, tmp_path / "replay.gif", video_length=5, sb3_replay=sb3_replay)

    assert agent.observations
    assert all(np.array_equal(observation, [2, 2, 2]) for observation in agent.observations)


def test_sb3_recording_preprocesses_vectorized_observations_with_the_agents_features_extractor(tmp_path, monkeypatch):
    monkeypatch.setattr(video_recording.subprocess, "run", lambda command, **kwargs: FFMPEG_SUCCESS)
    agent = ConstantActionAgent(features_extractor=Doubling())
    environment = DummyVecEnv([lambda: Toy(observation_space=spaces.Box(1, 1, (3,), np.float32), episode_length=3)])

    record_video(agent, environment, tmp_path / "replay.mp4", video_length=5)

    assert agent.observations
    assert all(np.array_equal(observation, [2, 2, 2]) for observation in agent.observations)


class ClosingToy(Toy):
    created = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        ClosingToy.created.append(self)


@pytest.mark.parametrize("sb3_replay", [False, True], ids=["simple", "sb3"])
@pytest.mark.parametrize("returns_list", [False, True], ids=["environment", "list"])
def test_recording_creates_the_environment_of_a_factory_and_closes_it(tmp_path, monkeypatch, sb3_replay, returns_list):
    monkeypatch.setattr(video_recording.subprocess, "run", lambda command, **kwargs: FFMPEG_SUCCESS)
    ClosingToy.created = []
    agent = ConstantActionAgent(features_extractor=Doubling())

    def env_func():
        observation_space = spaces.Box(1, 1, (3,), np.float32)
        if not returns_list:
            return ClosingToy(observation_space=observation_space, episode_length=3)
        return [ClosingToy(observation_space=observation_space, episode_length=3) for _ in range(2)]

    record_video(agent, (Toy(), env_func), tmp_path / "replay.gif", video_length=5, sb3_replay=sb3_replay)

    assert agent.observations
    assert all(np.array_equal(observation, [2, 2, 2]) for observation in agent.observations)
    assert ClosingToy.created and all(environment.closed for environment in ClosingToy.created)


def test_sb3_recording_rejects_unsupported_environments(tmp_path):
    with pytest.raises(ValueError, match="gym.Env or stable_baselines3"):
        record_video(ConstantActionAgent(), ToyParallel(), tmp_path / "replay.mp4")


@pytest.mark.parametrize("environment", [Toy(episode_length=3), DummyVecEnv([lambda: Toy(episode_length=3)])])
def test_sb3_recording_converts_the_recorded_video_with_ffmpeg(tmp_path, monkeypatch, environment):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return FFMPEG_SUCCESS

    monkeypatch.setattr(video_recording.subprocess, "run", run)
    file_path = tmp_path / "replay.mp4"

    record_video(ConstantActionAgent(), environment, file_path, video_length=5)

    assert len(commands) == 1
    assert commands[0][:3] == ["ffmpeg", "-y", "-i"]
    assert commands[0][4:] == ["-vcodec", "h264", str(file_path)]


def test_sb3_recording_raises_ffmpeg_failures_with_their_output(tmp_path, monkeypatch):
    failure = SimpleNamespace(returncode=1, stderr="Invalid data found when processing input")
    monkeypatch.setattr(video_recording.subprocess, "run", lambda command, **kwargs: failure)

    with pytest.raises(RuntimeError, match="ffmpeg failed with exit code 1: Invalid data found when processing input"):
        record_video(ConstantActionAgent(), Toy(episode_length=3), tmp_path / "replay.mp4", video_length=5)


def test_sb3_recording_raises_agent_errors(tmp_path):
    class FailingAgent(ConstantActionAgent):
        def choose_action(self, observation, deterministic=False, *args, **kwargs):
            raise RuntimeError("policy failed")

    with pytest.raises(RuntimeError, match="policy failed"):
        record_video(FailingAgent(), Toy(), tmp_path / "replay.mp4", video_length=5)
    assert not (tmp_path / "replay.mp4").exists()


def test_interrupted_sb3_recording_stops_closes_the_recorder_and_saves_no_video(tmp_path, monkeypatch):
    class InterruptingAgent(ConstantActionAgent):
        def choose_action(self, observation, deterministic=False, *args, **kwargs):
            if len(self.observations) == 3:
                raise KeyboardInterrupt
            return super().choose_action(observation, deterministic, *args, **kwargs)

    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return FFMPEG_SUCCESS

    monkeypatch.setattr(video_recording.subprocess, "run", run)
    agent = InterruptingAgent()
    environment = Toy(episode_length=10)

    with pytest.raises(KeyboardInterrupt):
        record_video(agent, environment, tmp_path / "replay.mp4", video_length=5)

    assert len(agent.observations) == 3
    assert commands == []
    assert environment.closed  # closing the recorder closes the environment it records
    assert not (tmp_path / "replay.mp4").exists()


@needs_ffmpeg
def test_sb3_recording_writes_the_video(tmp_path):
    file_path = tmp_path / "replay.mp4"
    record_video(ConstantActionAgent(), Toy(episode_length=3), file_path, video_length=5)
    assert file_path.stat().st_size > 0


@needs_ffmpeg
def test_sb3_recording_writes_the_video_to_a_path_with_spaces(tmp_path):
    folder = tmp_path / "my videos"
    folder.mkdir()
    file_path = folder / "replay video.mp4"

    record_video(ConstantActionAgent(), Toy(episode_length=3), file_path, video_length=5)

    assert file_path.exists()


class ContextRecordingAgent(ConstantActionAgent):
    """Records the episode context which `record_video` passes to `choose_action`."""

    def __init__(self):
        super().__init__()
        self.contexts = []
        self.episode_keys = set()

    def choose_action(self, observation, deterministic=False, *args, **kwargs):
        self.contexts.append((kwargs["reward"], kwargs["episode_start"]))
        self.episode_keys.add(kwargs["episode_key"])
        return super().choose_action(observation, deterministic, *args, **kwargs)


@pytest.mark.parametrize("sb3_replay", [False, True], ids=["simple", "sb3"])
def test_recording_passes_the_episode_context_to_the_agent(tmp_path, monkeypatch, sb3_replay):
    monkeypatch.setattr(video_recording.subprocess, "run", lambda command, **kwargs: FFMPEG_SUCCESS)
    agent = ContextRecordingAgent()

    record_video(agent, Toy(episode_length=3), tmp_path / "replay.gif", video_length=5, sb3_replay=sb3_replay)

    # Episodes of 3 steps with reward 1: the first step without reward, then the previous step's reward
    episode = [(0.0, True), (1.0, False), (1.0, False)]
    # Simple: whole episodes until 5 frames (4 per episode); SB3: 5 steps
    assert agent.contexts == (episode * 2 if not sb3_replay else (episode * 2)[:5])
    assert len(agent.episode_keys) == 1


@pytest.mark.parametrize("from_factory", [False, True], ids=["vec_env", "factory"])
def test_sb3_recording_acts_in_every_sub_environment_of_a_vec_env(tmp_path, monkeypatch, from_factory):
    monkeypatch.setattr(video_recording.subprocess, "run", lambda command, **kwargs: FFMPEG_SUCCESS)
    agent = ContextRecordingAgent()

    def env_func():
        return DummyVecEnv([lambda: Toy(episode_length=3), lambda: Toy(episode_length=3)])

    environment = (Toy(), env_func) if from_factory else env_func()
    record_video(agent, environment, tmp_path / "replay.mp4", video_length=5)

    # One action per sub-environment and step, each with the context of its own episode
    assert len(agent.contexts) == 2 * 5
    assert len(agent.episode_keys) == 2
    episode = [(0.0, True), (1.0, False), (1.0, False)]
    assert agent.contexts[0::2] == agent.contexts[1::2] == (episode * 2)[:5]


@pytest.mark.parametrize("from_factory", [False, True], ids=["environment", "factory"])
def test_sb3_recording_passes_dict_observations_of_the_sub_environment(tmp_path, monkeypatch, from_factory):
    monkeypatch.setattr(video_recording.subprocess, "run", lambda command, **kwargs: FFMPEG_SUCCESS)
    agent = ConstantActionAgent()
    observation_space = spaces.Dict({"x": spaces.Box(1, 1, (3,), np.float32), "y": spaces.Discrete(2)})

    def env_func():
        return Toy(observation_space=observation_space, episode_length=3)

    environment = (Toy(), env_func) if from_factory else env_func()
    record_video(agent, environment, tmp_path / "replay.mp4", video_length=5)

    assert len(agent.observations) == 5
    for observation in agent.observations:
        assert set(observation) == {"x", "y"}
        np.testing.assert_array_equal(observation["x"], [1, 1, 1])


class FailingClosingToy(ClosingToy):
    def close(self):
        super().close()
        raise RuntimeError("close failed")


def test_recording_closes_all_environments_of_a_factory_even_if_closing_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(video_recording.subprocess, "run", lambda command, **kwargs: FFMPEG_SUCCESS)
    ClosingToy.created = []

    def env_func():
        return [ClosingToy(episode_length=3), FailingClosingToy(episode_length=3), ClosingToy(episode_length=3)]

    with pytest.raises(RuntimeError, match="close failed"):
        record_video(ConstantActionAgent(), (Toy(), env_func), tmp_path / "replay.mp4", video_length=5)

    assert len(ClosingToy.created) == 3 and all(environment.closed for environment in ClosingToy.created)
