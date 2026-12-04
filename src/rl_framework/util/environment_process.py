import multiprocessing
import traceback
from functools import partial
from typing import Callable

import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv


def _identity(environment: gym.Env) -> gym.Env:
    return environment


def _serve(remote, environment_function: Callable) -> None:
    environment = None
    try:
        environment = environment_function()
        if not isinstance(environment, VecEnv):
            environments = environment if isinstance(environment, list) else [environment]
            environment = DummyVecEnv([partial(_identity, env) for env in environments])
        remote.send((environment.num_envs, environment.observation_space, environment.action_space))
        while True:
            method, args, kwargs = remote.recv()
            remote.send(getattr(environment, method)(*args, **kwargs))
            if method == "close":
                return
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception:
        remote.send(RuntimeError(f"Environment process failed:\n{traceback.format_exc()}"))
    if environment is not None:
        environment.close()


class EnvironmentProcess(VecEnv):
    """The environment(s) of an environment factory, created, stepped and closed in a spawned process."""

    def __init__(self, environment_function: Callable):
        context = multiprocessing.get_context("spawn")
        self.remote, worker_remote = context.Pipe()
        self.process = context.Process(target=_serve, args=(worker_remote, environment_function))
        self.process.start()
        worker_remote.close()
        self.closed = False
        super().__init__(*self._receive())

    def _receive(self):
        result = self.remote.recv()
        if isinstance(result, RuntimeError):
            self.closed = True
            self.process.join()
            raise result
        return result

    def _call(self, method: str, *args, **kwargs):
        self.remote.send((method, args, kwargs))
        return self._receive()

    def reset(self):
        return self._call("reset")

    def step_async(self, actions) -> None:
        self._call("step_async", actions)

    def step_wait(self):
        return self._call("step_wait")

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._call("close")
        except (EOFError, BrokenPipeError):
            pass  # the process has ended
        self.process.join(timeout=60)
        if self.process.is_alive():
            self.process.terminate()

    def get_attr(self, attr_name, indices=None):
        return self._call("get_attr", attr_name, indices)

    def set_attr(self, attr_name, value, indices=None) -> None:
        return self._call("set_attr", attr_name, value, indices)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return self._call("env_method", method_name, *method_args, indices=indices, **method_kwargs)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return self._call("env_is_wrapped", wrapper_class, indices)
