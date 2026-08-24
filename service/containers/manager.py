"""
Container Manager - orchestrates sub-container lifecycle.

Manages Docker containers via the Docker SDK, with:
- On-demand start (start when first request arrives)
- Idle timeout (auto-stop after inactivity)
- Health monitoring with optional auto-restart
- GPU allocation tracking
- Shared containers (multiple services can share one container)
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

import docker
import docker.types
import httpx

from service.config import get_config
from .models import ContainerDefinition, ContainerState, ContainerStatus
from .gpu import GPUAllocator

logger = logging.getLogger(__name__)

# A container that served a request this recently is assumed busy rather than dead,
# so a failed health poll does not recycle it out from under an in-flight request.
HEALTH_BUSY_GRACE_SECONDS = 300
# ...but keep an escape hatch: this many times the configured retry count and it is
# treated as hung regardless, so a genuinely wedged container still gets recovered.
HEALTH_HUNG_MULTIPLIER = 8


def _now():
    return datetime.now(timezone.utc)


class RequestGuard:
    """
    Marks a container busy for the lifetime of one request, then stamps it idle.

    Acquired when a request starts and released when the caller has the last byte
    -- which for a streaming response is long after the handler returned, so the
    release is tied to the response finishing rather than to the function exiting.

    Release is idempotent: the streaming path can be torn down more than once
    (client disconnect plus normal completion) and a double decrement would mark a
    busy container idle while it is still generating.
    """

    def __init__(self, state):
        self._state = state
        if state is not None:
            state.in_flight += 1

    def release(self):
        state, self._state = self._state, None
        if state is None:
            return
        state.in_flight = max(0, state.in_flight - 1)
        state.last_request_at = _now()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False


class ContainerManager:
    def __init__(self, definitions: dict[str, ContainerDefinition], defaults: dict[str, Any]):
        self.definitions = definitions
        self.defaults = defaults
        self.states: dict[str, ContainerState] = {}
        self.gpu = GPUAllocator()
        self._locks: dict[str, asyncio.Lock] = {}
        self._reaper_task: asyncio.Task | None = None
        self._health_task: asyncio.Task | None = None

        config = get_config()
        self.project_name = config.custom.get(
            "compose_project_name", "aify"
        )
        self.network_name = config.custom.get(
            "network_name", f"{self.project_name}-network"
        )

        # Initialize states and locks
        for name, defn in self.definitions.items():
            self.states[name] = ContainerState(name=name, internal_port=defn.internal_port)
            self._locks[name] = asyncio.Lock()

        # Connect to Docker
        try:
            self.docker = docker.from_env()
            self.docker.ping()
            logger.info("Docker client connected")
        except Exception as e:
            logger.error(f"Docker client failed: {e}")
            self.docker = None

        self._reconcile_existing()

    def _reconcile_existing(self):
        """Check Docker for containers we manage that might already be running."""
        if not self.docker:
            return
        try:
            containers = self.docker.containers.list(
                filters={"label": "aify.managed=true"}, all=True,
            )
            for container in containers:
                name = container.labels.get("aify.name", "")
                if name not in self.states:
                    continue
                # Per-container guard: one bad container must not abort the whole sweep.
                try:
                    state = self.states[name]
                    defn_for_check = self.definitions.get(name)
                    if defn_for_check is not None and (
                        self._image_is_stale(container, defn_for_check.image)
                        or self._config_is_stale(container, defn_for_check)
                    ):
                        # Adopting this would keep serving the pre-rebuild image, or the
                        # pre-edit model config, forever. Drop it and let the next request
                        # recreate it.
                        logger.info(
                            f"Image or config changed for {name} — discarding stale "
                            f"container, will recreate on next request"
                        )
                        try:
                            container.remove(force=True)
                        except Exception as e:
                            logger.warning(f"Could not remove stale container {name}: {e}")
                        state.status = ContainerStatus.STOPPED
                        continue
                    if container.status == "running":
                        state.status = ContainerStatus.RUNNING
                        state.container_id = container.id
                        state.container_hostname = container.name
                        state.started_at = _now()
                        state.last_request_at = _now()
                        defn = self.definitions[name]
                        if defn.gpu.device_ids:
                            self.gpu.allocate(name, defn.gpu)
                        logger.info(f"Reconciled running container: {name}")
                    else:
                        state.status = ContainerStatus.STOPPED
                except Exception as e:
                    logger.warning(f"Reconcile skipped '{name}': {e}")
        except Exception as e:
            logger.warning(f"Reconciliation failed: {e}")

    @staticmethod
    def _config_is_stale(container, defn) -> bool:
        """
        True if the container was built from a different model config than the
        current one.

        The image check alone is not enough: a model's launch args come from a
        catalog entry on a shared volume, so editing it changes nothing Docker can
        see. The container keeps serving the old settings and looks perfectly
        healthy while doing it.
        """
        want = defn.labels.get("aify.config-hash")
        if not want:
            return False
        return container.labels.get("aify.config-hash") != want

    def sync_state_from_docker(self, name: str) -> None:
        """
        Demote a RUNNING state whose container is actually gone or stopped.

        Our state is in-memory, so anything that stops a container outside the
        router — `docker stop`, an OOM kill, a crash — leaves us believing it is
        still up. Callers that report or route on liveness should sync first,
        otherwise they confidently describe a container that exited minutes ago.
        """
        state = self.states.get(name)
        if not state or state.status != ContainerStatus.RUNNING:
            return
        if not self.docker or not state.container_hostname:
            return
        try:
            container = self.docker.containers.get(state.container_hostname)
            if container.status == "running":
                # Running, but possibly from a config we have since edited. Checking
                # only at router startup is not enough: model configs live on a mounted
                # volume, so editing one restarts nothing and `docker compose up -d`
                # sees no change. Without this, an edit silently does nothing for as
                # long as the container happens to stay up.
                defn = self.definitions.get(name)
                if defn is not None and self._config_is_stale(container, defn):
                    logger.info(
                        f"Config changed for {name} — stopping so the next request "
                        f"recreates it with the new settings"
                    )
                    try:
                        container.remove(force=True)
                    except Exception as e:
                        logger.warning(f"Could not remove {name} after config change: {e}")
                else:
                    return
        except Exception:
            pass

        state.status = ContainerStatus.STOPPED
        state.container_id = None
        state.container_hostname = None

    def resolve_url(self, name: str) -> str | None:
        """Get the URL for a container, resolving shared_with references."""
        if name not in self.definitions:
            return None
        defn = self.definitions[name]
        if defn.shared_with:
            target_state = self.states.get(defn.shared_with)
            return target_state.internal_url if target_state else None
        state = self.states.get(name)
        return state.internal_url if state else None

    def _image_is_stale(self, container, image_tag: str) -> bool:
        """
        True if an existing container was created from a different image than the tag
        currently resolves to (i.e. the image was rebuilt since the container was made).

        Fails safe: if the tag can't be resolved locally we return False rather than
        destroying a working container.
        """
        try:
            expected = self.docker.images.get(image_tag).id
        except Exception:
            return False

        # Read the ID off the container's own attrs rather than container.image,
        # which does a lookup that 404s once the old image has been pruned.
        current = (container.attrs or {}).get("Image")
        if not current:
            return False
        return current != expected

    async def _admit_or_evict(self, name: str, defn) -> None:
        """
        Refuse to start a model the card cannot hold, evicting idle ones first.

        Gated here rather than in the routers because this is the single place
        every path funnels through -- the on-demand start, the container API and
        any future caller. An over-committed GPU does not raise; it pages to host
        and runs several times slower with nothing reporting a problem, so the
        only defence is not starting in the first place.
        """
        from service.containers.vram_budget import VramBudget

        budget = VramBudget.from_env()
        if not budget.enabled or defn.vram_mib <= 0:
            return

        resident, evictable = {}, set()
        for other, state in self.states.items():
            if other == name or state.status != ContainerStatus.RUNNING:
                continue
            mib = getattr(self.definitions.get(other), "vram_mib", 0)
            if mib <= 0:
                continue
            resident[other] = mib
            # Never evict something mid-request: that swaps a silent slowdown for
            # a dropped connection, which is not a trade worth making.
            if state.in_flight == 0:
                evictable.add(other)

        decision = budget.admit(name, defn.vram_mib, resident, evictable)
        if not decision.ok:
            logger.error(f"Refusing to start '{name}': {decision.reason}")
            raise RuntimeError(decision.reason)

        for victim in decision.evict:
            logger.info(
                f"Evicting '{victim}' to make room for '{name}' "
                f"({resident[victim]} MiB freed)"
            )
            await self.stop_container(victim)

    async def start_container(self, name: str) -> ContainerState:
        """Start a container. Handles sharing, GPU allocation, Docker API, health checks."""
        if name not in self.definitions:
            raise ValueError(f"Unknown container: {name}")

        defn = self.definitions[name]

        await self._admit_or_evict(name, defn)

        # If shared, redirect to the target container
        if defn.shared_with:
            target = defn.shared_with
            if target not in self.definitions:
                raise ValueError(f"Container '{name}' shares with unknown '{target}'")
            target_state = self.states.get(target)
            if target_state and target_state.status == ContainerStatus.RUNNING:
                # Update our state to reflect we're "running" via the shared target
                self.states[name].status = ContainerStatus.RUNNING
                self.states[name].container_hostname = target_state.container_hostname
                self.states[name].internal_port = target_state.internal_port
                return self.states[name]
            # Target not running - start it
            result = await self.start_container(target)
            self.states[name].status = ContainerStatus.RUNNING
            self.states[name].container_hostname = result.container_hostname
            self.states[name].internal_port = result.internal_port
            return self.states[name]

        async with self._locks[name]:
            state = self.states[name]

            if state.status == ContainerStatus.RUNNING:
                return state

            if not self.docker:
                state.status = ContainerStatus.FAILED
                state.error_message = "Docker client not available"
                raise RuntimeError("Docker client not available")

            # Check GPU availability
            ok, reason = self.gpu.can_allocate(name, defn.gpu)
            if not ok:
                state.status = ContainerStatus.FAILED
                state.error_message = f"GPU: {reason}"
                raise RuntimeError(f"Cannot start {name}: {reason}")

            state.status = ContainerStatus.STARTING
            state.error_message = None
            container_name = f"{self.project_name}-{name}"

            try:
                # Try to reuse existing stopped container (faster than recreate)
                container = None
                try:
                    old = self.docker.containers.get(container_name)
                    if self._image_is_stale(old, defn.image) or self._config_is_stale(old, defn):
                        # Reusing would pin the container to the old image or the old
                        # model config, so neither a rebuild nor a config edit would
                        # ever take effect.
                        logger.info(
                            f"Image or config changed for {container_name} — recreating instead of reusing"
                        )
                        old.remove(force=True)
                    elif old.status in ("exited", "created"):
                        logger.info(f"Restarting existing container: {container_name}")
                        old.start()
                        container = old
                    elif old.status == "running":
                        container = old
                    else:
                        old.remove(force=True)
                except docker.errors.NotFound:
                    pass

                if container is None:
                    # Create new container
                    # Ensure volumes exist
                    volumes = {}
                    for vol_name, mount_path in defn.volumes.items():
                        try:
                            self.docker.volumes.get(vol_name)
                        except docker.errors.NotFound:
                            self.docker.volumes.create(vol_name)
                        volumes[vol_name] = {"bind": mount_path, "mode": "rw"}

                    # GPU device requests — pass all GPUs if available
                    device_requests = []
                    if defn.gpu.device_ids:
                        device_requests.append(
                            docker.types.DeviceRequest(
                                device_ids=defn.gpu.device_ids,
                                capabilities=[["gpu"]],
                            )
                        )
                    elif defn.group == "inference":
                        # Auto-detect: give inference containers GPU access
                        device_requests.append(
                            docker.types.DeviceRequest(
                                count=-1, capabilities=[["gpu"]],
                            )
                        )

                    labels = {
                        "aify.managed": "true",
                        "aify.name": name,
                        "aify.group": defn.group,
                        # Docker Desktop compose grouping
                        "com.docker.compose.project": self.project_name,
                        "com.docker.compose.service": name,
                        "com.docker.compose.container-number": "1",
                        "com.docker.compose.oneoff": "False",
                        **defn.labels,
                    }

                    container = self.docker.containers.run(
                        image=defn.image,
                        name=container_name,
                        command=defn.command if defn.command else None,
                        detach=True,
                        network=self.network_name,
                        volumes=volumes,
                        environment=dict(defn.environment),
                        labels=labels,
                        device_requests=device_requests if device_requests else None,
                        mem_limit=defn.resources.memory_limit,
                        nano_cpus=int(float(defn.resources.cpu_limit) * 1e9),
                        restart_policy={"Name": "no"},
                    )

                state.container_id = container.id
                state.container_hostname = container_name

                if defn.gpu.device_ids:
                    self.gpu.allocate(name, defn.gpu)

                # Wait for health
                healthy = await self._wait_for_health(
                    container_name, defn.internal_port,
                    defn.health_check.endpoint,
                    defn.startup_timeout_seconds,
                    defn.health_check.interval_seconds,
                )

                if healthy:
                    state.status = ContainerStatus.RUNNING
                    state.started_at = _now()
                    state.last_request_at = _now()
                    state.consecutive_health_failures = 0
                    logger.info(f"Container started: {name} -> {container_name}:{defn.internal_port}")
                else:
                    state.status = ContainerStatus.FAILED
                    state.error_message = "Health check timeout"
                    container.stop(timeout=10)
                    container.remove(force=True)
                    self.gpu.release_with_fraction(name, defn.gpu)
                    raise RuntimeError(f"Container {name} failed health check within {defn.startup_timeout_seconds}s")

                return state

            except docker.errors.ImageNotFound:
                state.status = ContainerStatus.FAILED
                state.error_message = f"Image not found: {defn.image}. Run: docker pull {defn.image}"
                self.gpu.release_with_fraction(name, defn.gpu)
                raise
            except Exception as e:
                if state.status == ContainerStatus.STARTING:
                    state.status = ContainerStatus.FAILED
                    state.error_message = str(e)
                self.gpu.release_with_fraction(name, defn.gpu)
                raise

    async def stop_container(self, name: str, timeout: int = 30):
        """Stop and remove a container."""
        if name not in self.states:
            raise ValueError(f"Unknown container: {name}")

        defn = self.definitions[name]

        if defn.shared_with:
            self.states[name].status = ContainerStatus.STOPPED
            return

        async with self._locks[name]:
            state = self.states[name]
            if state.status not in (ContainerStatus.RUNNING, ContainerStatus.FAILED, ContainerStatus.STARTING):
                return

            state.status = ContainerStatus.STOPPING

            if self.docker and state.container_id:
                try:
                    container = self.docker.containers.get(state.container_id)
                    container.stop(timeout=timeout)
                    # Keep stopped container for fast restart (don't remove)
                except docker.errors.NotFound:
                    pass
                except Exception as e:
                    logger.error(f"Error stopping {name}: {e}")

            self.gpu.release_with_fraction(name, defn.gpu)
            state.status = ContainerStatus.STOPPED
            state.container_id = None
            state.container_hostname = None

            # Also mark containers sharing this one as stopped
            for other_name, other_defn in self.definitions.items():
                if other_defn.shared_with == name:
                    self.states[other_name].status = ContainerStatus.STOPPED

            logger.info(f"Container stopped: {name}")

    async def restart_container(self, name: str):
        await self.stop_container(name)
        return await self.start_container(name)

    def get_container_logs(self, name: str, tail: int = 100) -> str:
        state = self.states.get(name)
        if not state or not state.container_id or not self.docker:
            return ""
        try:
            container = self.docker.containers.get(state.container_id)
            return container.logs(tail=tail).decode("utf-8", errors="replace")
        except Exception as e:
            return f"Error: {e}"

    async def pull_image(self, name: str) -> str:
        if name not in self.definitions:
            raise ValueError(f"Unknown container: {name}")
        if not self.docker:
            raise RuntimeError("Docker client not available")
        defn = self.definitions[name]
        logger.info(f"Pulling image: {defn.image}")
        loop = asyncio.get_running_loop()
        image = await loop.run_in_executor(None, self.docker.images.pull, defn.image)
        return f"Pulled {image.tags}"

    def list_containers(self) -> dict:
        result = {}
        for name, state in self.states.items():
            defn = self.definitions[name]
            entry = {
                "status": state.status.value,
                "image": defn.image,
                "group": defn.group or "default",
                "gpu_devices": defn.gpu.device_ids,
                "gpu_memory_fraction": defn.gpu.memory_fraction,
                "idle_timeout": defn.idle_timeout_seconds,
                "auto_start": defn.auto_start,
                "internal_url": state.internal_url,
            }
            if defn.shared_with:
                entry["shared_with"] = defn.shared_with
                target_state = self.states.get(defn.shared_with)
                entry["resolved_url"] = target_state.internal_url if target_state else None
            if state.status == ContainerStatus.RUNNING:
                entry["uptime_seconds"] = (_now() - state.started_at).total_seconds() if state.started_at else 0
                entry["idle_seconds"] = state.idle_seconds
            if state.error_message:
                entry["error"] = state.error_message
            result[name] = entry
        return result

    def get_groups(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for name, defn in self.definitions.items():
            groups.setdefault(defn.group or "default", []).append(name)
        return groups

    async def _wait_for_health(
        self, hostname: str, port: int, endpoint: str, timeout: int, interval: int,
    ) -> bool:
        url = f"http://{hostname}:{port}{endpoint}"
        deadline = asyncio.get_running_loop().time() + timeout
        async with httpx.AsyncClient(timeout=5.0) as client:
            while asyncio.get_running_loop().time() < deadline:
                try:
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        return True
                except Exception:
                    pass
                await asyncio.sleep(interval)
        return False

    async def start_background_tasks(self):
        self._reaper_task = asyncio.create_task(self._idle_reaper_loop())
        self._health_task = asyncio.create_task(self._health_monitor_loop())

        # Start all auto_start containers in parallel as background tasks
        # (don't block lifespan — model downloads can take minutes)
        async def _auto_start(name):
            try:
                await self.start_container(name)
            except Exception as e:
                logger.error(f"Auto-start failed for {name}: {e}")

        self._auto_start_tasks = [
            asyncio.create_task(_auto_start(name))
            for name, defn in self.definitions.items()
            if defn.auto_start
        ]

    async def stop_background_tasks(self):
        for task in [self._reaper_task, self._health_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    def begin_request(self, name: str) -> RequestGuard:
        """Mark a container busy until the returned guard is released."""
        return RequestGuard(self.states.get(name))

    async def _idle_reaper_loop(self):
        while True:
            await asyncio.sleep(30)
            # Snapshot names to avoid dict mutation during iteration
            names = list(self.states.keys())
            for name in names:
                state = self.states.get(name)
                if not state or state.status != ContainerStatus.RUNNING:
                    continue
                defn = self.definitions[name]
                if defn.idle_timeout_seconds == 0 or defn.shared_with:
                    continue
                if state.idle_seconds > defn.idle_timeout_seconds:
                    logger.info(f"Idle reaper: stopping {name} (idle {state.idle_seconds:.0f}s)")
                    try:
                        await self.stop_container(name)
                    except Exception as e:
                        logger.error(f"Idle reaper error for {name}: {e}")

    async def _health_monitor_loop(self):
        while True:
            await asyncio.sleep(10)
            names = list(self.states.keys())
            for name in names:
                state = self.states.get(name)
                if not state or state.status != ContainerStatus.RUNNING:
                    continue
                defn = self.definitions[name]
                if defn.shared_with:
                    continue

                try:
                    url = f"http://{state.container_hostname}:{state.internal_port}{defn.health_check.endpoint}"
                    async with httpx.AsyncClient(timeout=float(defn.health_check.timeout_seconds)) as client:
                        resp = await client.get(url)
                        if resp.status_code == 200:
                            state.consecutive_health_failures = 0
                        else:
                            state.consecutive_health_failures += 1
                except Exception:
                    state.consecutive_health_failures += 1

                if state.consecutive_health_failures >= defn.health_check.retries:
                    # Busy is not dead. A 5s health timeout is shorter than plenty of
                    # legitimate work — a cold prefill at 256k context, or a model that
                    # has been pushed into VRAM oversubscription (on Windows that pages
                    # to system RAM and degrades ~2x rather than failing). Restarting
                    # then kills an in-flight generation and looks like an unrelated
                    # crash to whatever was waiting on it.
                    #
                    # So require the container to look idle too. Escalate anyway well
                    # past that point, since something still silent after minutes of
                    # no traffic is genuinely hung rather than working.
                    hard_limit = defn.health_check.retries * HEALTH_HUNG_MULTIPLIER
                    serving = state.idle_seconds < HEALTH_BUSY_GRACE_SECONDS
                    if serving and state.consecutive_health_failures < hard_limit:
                        logger.warning(
                            f"Health: {name} failed {state.consecutive_health_failures}x but "
                            f"served a request {state.idle_seconds:.0f}s ago — treating as busy, "
                            f"not restarting"
                        )
                        continue

                    logger.error(f"Health: {name} failed {state.consecutive_health_failures}x, restarting")
                    state.status = ContainerStatus.FAILED
                    try:
                        await self.restart_container(name)
                    except Exception as e:
                        logger.error(f"Auto-restart failed for {name}: {e}")

    async def shutdown(self):
        await self.stop_background_tasks()
        from .proxy import close_client
        await close_client()


def load_container_definitions(config_data: dict) -> tuple[dict[str, ContainerDefinition], dict]:
    """Parse container definitions from service.json, merging defaults."""
    containers_config = config_data.get("containers", {})
    defaults = containers_config.get("defaults", {})
    definitions_raw = containers_config.get("definitions", {})

    definitions = {}
    for name, raw in definitions_raw.items():
        merged = {**defaults}
        for key, value in raw.items():
            if isinstance(value, dict) and key in merged and isinstance(merged[key], dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        definitions[name] = ContainerDefinition(**merged)

    # Validate shared_with references
    for name, defn in definitions.items():
        if defn.shared_with and defn.shared_with not in definitions:
            raise ValueError(
                f"Container '{name}' has shared_with='{defn.shared_with}' "
                f"but '{defn.shared_with}' is not defined. "
                f"Available: {list(definitions.keys())}"
            )

    return definitions, defaults
