from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from desktop_env.desktop_env import DesktopEnv


@dataclass(frozen=True)
class EnvSpec:
    provider_name: str = "docker"
    region: str = "us-east-1"
    path_to_vm: str | None = None
    snapshot_name: str = "init_state"
    action_space: str = "pyautogui"
    screen_width: int = 1920
    screen_height: int = 1080
    headless: bool = False
    os_type: str = "Ubuntu"
    require_a11y_tree: bool = False
    require_terminal: bool = False
    enable_proxy: bool = False
    client_password: str = ""


class WorkerLocalEnvPool:
    """Lazy, worker-local OSWorld environment cache.

    Ray creates one AgentLoopWorker per rollout worker. Keeping the environment
    in that process avoids paying Docker startup for every trajectory while
    preserving OSWorld's reset semantics between tasks.
    """

    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec
        self._env: DesktopEnv | None = None

    def get(self) -> DesktopEnv:
        if self._env is None:
            self._env = DesktopEnv(
                path_to_vm=self.spec.path_to_vm,
                action_space=self.spec.action_space,
                provider_name=self.spec.provider_name,
                region=self.spec.region,
                snapshot_name=self.spec.snapshot_name,
                screen_size=(self.spec.screen_width, self.spec.screen_height),
                headless=self.spec.headless,
                os_type=self.spec.os_type,
                require_a11y_tree=self.spec.require_a11y_tree,
                require_terminal=self.spec.require_terminal,
                enable_proxy=self.spec.enable_proxy,
                client_password=self.spec.client_password,
            )
        return self._env

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None


_POOLS: dict[tuple[Any, ...], WorkerLocalEnvPool] = {}


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}


def spec_from_env() -> EnvSpec:
    return EnvSpec(
        provider_name=os.getenv("OSWORLD_PROVIDER_NAME", "docker"),
        region=os.getenv("OSWORLD_REGION", "us-east-1"),
        path_to_vm=os.getenv("OSWORLD_PATH_TO_VM") or None,
        snapshot_name=os.getenv("OSWORLD_SNAPSHOT_NAME", "init_state"),
        action_space=os.getenv("OSWORLD_ACTION_SPACE", "pyautogui"),
        screen_width=int(os.getenv("OSWORLD_SCREEN_WIDTH", "1920")),
        screen_height=int(os.getenv("OSWORLD_SCREEN_HEIGHT", "1080")),
        headless=_env_flag("OSWORLD_HEADLESS", False),
        os_type=os.getenv("OSWORLD_OS_TYPE", "Ubuntu"),
        require_a11y_tree=_env_flag("OSWORLD_REQUIRE_A11Y_TREE", False),
        require_terminal=_env_flag("OSWORLD_REQUIRE_TERMINAL", False),
        enable_proxy=_env_flag("OSWORLD_ENABLE_PROXY", False),
        client_password=os.getenv("OSWORLD_CLIENT_PASSWORD", ""),
    )


def get_worker_env_pool(spec: EnvSpec | None = None) -> WorkerLocalEnvPool:
    spec = spec or spec_from_env()
    key = tuple(spec.__dict__.items())
    if key not in _POOLS:
        _POOLS[key] = WorkerLocalEnvPool(spec)
    return _POOLS[key]

