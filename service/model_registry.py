"""
aify-llamacpp-router — Model Registry

Parses MODELS env var, reads model catalog configs, and generates
ContainerDefinition entries for each model. Manages the mapping
from model name → sub-container.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

from service.containers.models import ContainerDefinition, HealthCheckConfig, ResourceConfig

logger = logging.getLogger(__name__)


class ModelEntry:
    """A model in the registry."""

    def __init__(self, name: str, catalog_config: dict, container_name: str):
        self.name = name
        self.catalog = catalog_config
        self.container_name = container_name

    @property
    def model_type(self) -> str:
        return self.catalog.get("type", "chat")

    @property
    def is_embedding(self) -> bool:
        return self.model_type == "embedding"

    @property
    def alias_of(self) -> Optional[str]:
        """The model whose container this name serves, or None for a real model."""
        return self.catalog.get("alias_of")

    @property
    def request_defaults(self) -> dict:
        return self.catalog.get("request_defaults", {})

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "type": self.model_type,
            "container": self.container_name,
            "description": self.catalog.get("description", ""),
        }
        if self.alias_of:
            d["alias_of"] = self.alias_of
        return d


class ModelRegistry:
    """
    Registry of models. Each model maps to an aify-llamacpp sub-container.

    Reads MODELS env var (comma-separated model names) and generates
    container definitions for the ContainerManager.
    """

    def __init__(self, config_dir: str = "/app/config"):
        self.config_dir = config_dir
        self.catalog_dir = Path(config_dir) / "models"
        self.models: Dict[str, ModelEntry] = {}
        self._llamacpp_image = os.getenv("LLAMACPP_IMAGE", "aify-llamacpp:latest")
        self._llamacpp_data_volume = os.getenv("LLAMACPP_DATA_VOLUME", "llamacpp-shared-models")
        self._network_name = os.getenv("COMPOSE_PROJECT_NAME", "llamacpp-router") + "-network"
        self._gpu_per_model = float(os.getenv("GPU_FRACTION_PER_MODEL", "0.0"))

    def load_models_from_env(self) -> List[str]:
        """Parse MODELS env var, register each model."""
        models_str = os.getenv("MODELS", "")
        if not models_str:
            logger.warning("MODELS env var not set — no models will be loaded")
            return []

        model_names = [m.strip() for m in models_str.split(",") if m.strip()]
        loaded = []

        for name in model_names:
            try:
                self._register_model(name)
                loaded.append(name)
            except Exception as e:
                logger.error(f"Failed to register model '{name}': {e}")

        logger.info(f"Registered {len(loaded)} models: {loaded}")
        return loaded

    def sync_configs_to_data_volume(self) -> dict[str, str]:
        """
        Copy model catalogs onto the shared volume, and verify they landed.

        Returns {filename: sha256} read back FROM THE VOLUME -- not from the repo.
        That distinction is the whole point: the sub-container builds its launch
        arguments from the volume copy, so hashing the repo copy certifies a file
        the operation never reads. A stale volume once left a model serving at
        262144 context for half an hour after the repo had been set to 196608,
        while the config-drift check compared repo against repo and agreed.

        Raises on failure. This used to log and return normally, which made a
        failed sync indistinguishable from a successful one -- the container then
        started from whatever the volume happened to hold, with nothing anywhere
        reporting a problem.
        """
        import docker
        import io
        import tarfile

        client = docker.from_env()

        # Find a container that has the data volume mounted (or inspect the volume directly)
        # Simpler: write configs into a temp container with the volume
        volume_name = self._llamacpp_data_volume
        models_dir = self.catalog_dir

        if not models_dir.exists():
            logger.warning(f"No catalog dir at {models_dir}")
            return

        config_files = list(models_dir.glob("*.json"))
        if not config_files:
            return

        # Create a tar archive with models/ directory containing all JSON configs
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for f in config_files:
                tar.add(str(f), arcname=f"models/{f.name}")
        buf.seek(0)

        # Use a temporary container to write configs and fix permissions for non-root sub-containers
        try:
            container = client.containers.run(
                "busybox:latest",
                command="sleep 60",  # must outlive put_archive + chmod + read-back
                volumes={volume_name: {"bind": "/data", "mode": "rw"}},
                remove=False,
                detach=True,
            )
            container.put_archive("/data", buf)
            container.exec_run("chmod -R 777 /data/models")

            # Read back what is actually on the volume. Writing without checking
            # leaves the one failure mode that matters undetected.
            written = self._read_back_hashes(container, [f.name for f in config_files])
            container.stop()
            container.remove(force=True)
        except Exception as e:
            logger.error(f"Failed to sync configs to data volume: {e}")
            raise

        expected = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in config_files
        }
        drifted = [n for n, h in expected.items() if written.get(n) != h]
        if drifted:
            raise RuntimeError(
                f"Catalogs did not land on volume '{volume_name}': {drifted}. "
                "Sub-containers would start from a stale config."
            )
        logger.info(f"Synced and verified {len(config_files)} model configs to volume '{volume_name}'")
        return written

    @staticmethod
    def _read_back_hashes(container, names: list[str]) -> dict[str, str]:
        """Hash each catalog as it now exists on the volume."""
        import io as _io
        import tarfile as _tarfile

        # One archive per catalog, never the directory. /data/models also holds the
        # GGUF weights -- tens of gigabytes -- and asking for the directory streams
        # all of it through the Docker API to read a few hundred bytes of JSON. That
        # hung router startup hard enough to look like a crash loop.
        out: dict[str, str] = {}
        for name in names:
            try:
                stream, _ = container.get_archive(f"/data/models/{name}")
            except Exception:
                continue  # absent from the volume; caller's comparison will fail
            raw = _io.BytesIO(b"".join(stream))
            with _tarfile.open(fileobj=raw, mode="r") as tar:
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    fh = tar.extractfile(member)
                    if fh is not None:
                        out[name] = hashlib.sha256(fh.read()).hexdigest()
        return out

    def reload_catalogs(self):
        """
        Re-read catalog files from disk into the in-memory registry.

        The registry is built once at startup, but the catalogs it was built from
        can change underneath it — and the sub-container reads the volume copy, not
        this one. Without a reload the router advertises the window it booted with
        while launching the one on disk: /v1/models said 196608 while the process
        ran 204800, so a client sized its context to a number nothing was using.
        Same defect as the stale volume copy, one layer up.
        """
        for name in list(self.models):
            try:
                self._register_model(name)
            except Exception as e:
                logger.error(f"Could not reload catalog for '{name}': {e}")

    def _read_catalog(self, name: str) -> dict:
        catalog_path = self.catalog_dir / f"{name}.json"
        if not catalog_path.exists():
            available = [p.stem for p in self.catalog_dir.glob("*.json")]
            raise FileNotFoundError(
                f"No catalog config for '{name}'. Available: {available}"
            )
        with open(catalog_path) as f:
            return json.load(f)

    def _register_model(self, name: str):
        """Register a model from catalog config.

        An entry with `alias_of` is a second name for another model's container: it
        inherits that model's catalog (so /v1/models reports the real context window),
        adds its own `request_defaults`, and never gets a container of its own.
        """
        catalog = self._read_catalog(name)
        target = catalog.get("alias_of")
        if target:
            target_catalog = self._read_catalog(target)
            if target_catalog.get("alias_of"):
                raise ValueError(f"'{name}' aliases '{target}', which is itself an alias")
            merged = {**target_catalog, **catalog}
            self.models[name] = ModelEntry(name, merged, f"llm-{target}")
            return

        container_name = f"llm-{name}"
        self.models[name] = ModelEntry(name, catalog, container_name)

    def get_model(self, name: str) -> Optional[ModelEntry]:
        return self.models.get(name)

    def list_models(self) -> List[dict]:
        return [m.to_dict() for m in self.models.values()]

    def generate_container_definitions(self) -> dict[str, ContainerDefinition]:
        """
        Generate ContainerDefinition objects for ContainerManager.
        Each model becomes an aify-llamacpp sub-container.
        """
        definitions = {}

        for name, entry in self.models.items():
            if entry.alias_of:
                continue  # served by its target's container
            container_name = entry.container_name
            catalog = entry.catalog

            # Environment for the aify-llamacpp container
            env = {
                "MODEL_NAME": name,
                "MODEL_DIR": "/data/models",
                "CONFIG_DIR": "/data",
                "SERVICE_PORT": "8080",
                "GPU_LAYERS": str(catalog.get("gpu_layers", -1)),
            }

            # Add HF_TOKEN if set in router
            hf_token = os.getenv("HF_TOKEN", "")
            if hf_token:
                env["HF_TOKEN"] = hf_token

            # GPU reservation
            if self._gpu_per_model > 0:
                env["GPU_FRACTION"] = str(self._gpu_per_model)

            definitions[container_name] = ContainerDefinition(
                image=self._llamacpp_image,
                internal_port=8080,
                environment=env,
                volumes={self._llamacpp_data_volume: "/data"},
                health_check=HealthCheckConfig(
                    endpoint="/health",
                    interval_seconds=15,
                    timeout_seconds=5,
                    retries=3,
                ),
                resources=ResourceConfig(
                    cpu_limit=os.getenv("LLAMACPP_CPU_LIMIT", "8"),
                    # 8g was the original default and it OOM-kills (exit 137) on a
                    # 16GB model: a long prompt needs host memory for the request,
                    # tokenization and llama.cpp's own buffers on top of the weights.
                    # Observed killing a 27B at a 150k-token prompt. Sized for the
                    # largest model served, not the smallest.
                    memory_limit=os.getenv("LLAMACPP_MEMORY_LIMIT", "32g"),
                ),
                # The launch args are built by the child from this catalog entry, which
                # lives on a shared volume rather than in the container spec -- so Docker
                # sees no change when it is edited. Stamp a hash so a stale container is
                # detectable; without it, editing a model config silently does nothing
                # until someone removes the container by hand.
                labels={
                    "aify.config-hash": hashlib.sha256(
                        json.dumps(catalog, sort_keys=True).encode()
                    ).hexdigest()[:16]
                },
                idle_timeout_seconds=catalog.get("idle_timeout_seconds", 600),
                vram_mib=int(catalog.get("vram_mib", 0)),
                startup_timeout_seconds=3600,  # model download can take 30+ min for large models
                auto_start=catalog.get("auto_start", False),
                group="inference",
            )

        # An alias whose target is not served would route to a container nobody
        # starts. Refuse it by name rather than let requests to it hang or 404 later.
        for name, entry in list(self.models.items()):
            if entry.alias_of and entry.container_name not in definitions:
                logger.error(f"Alias '{name}' targets '{entry.alias_of}', which is not in MODELS; not serving it")
                del self.models[name]

        return definitions

    def get_model_url(self, name: str, container_manager=None) -> Optional[str]:
        """Get the internal URL for a model's container."""
        entry = self.models.get(name)
        if not entry:
            return None

        if container_manager:
            url = container_manager.resolve_url(entry.container_name)
            if url:
                return url

        # Fallback: assume container name resolves via Docker DNS
        return f"http://{entry.container_name}:8080"
