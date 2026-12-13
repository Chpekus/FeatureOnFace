"""Hydra configuration loading for the generator and Compose GUI."""

import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.errors import HydraException
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

CONFIG_DIR = Path(__file__).resolve().with_name("configs")
MODEL_DIR = CONFIG_DIR / "models"


def load_config(path: Path, overrides: list[str] | None = None) -> dict:
    if path.suffix.casefold() == ".json":
        if overrides:
            raise ValueError("Hydra overrides require a .yaml config.")
        with path.open(encoding="utf-8") as file:
            cfg = json.load(file)
        if not isinstance(cfg, dict):
            raise ValueError(f"Config must contain a mapping: {path}")
        if "extends" in cfg:
            base = path.parent / cfg.pop("extends")
            return {**load_config(base), **cfg}
        return cfg

    if path.suffix.casefold() != ".yaml":
        raise ValueError("Use a .yaml Hydra config or a legacy .json config.")
    try:
        with initialize_config_dir(config_dir=str(path.resolve().parent), version_base="1.3"):
            resolved = compose(config_name=path.stem, overrides=overrides or [])
        return OmegaConf.to_container(resolved, resolve=True, throw_on_missing=True)
    except (HydraException, OmegaConfBaseException) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_model_profile(path: Path) -> dict:
    profile = load_config(path)
    backend = profile.get("backend")
    if backend not in {"flux", "minimax"}:
        raise ValueError(f"{path}: backend must be flux or minimax.")
    field = "model" if backend == "flux" else "api_model"
    settings = profile.get(field)
    if not isinstance(settings, dict) or not isinstance(settings.get("id"), str) or not settings["id"].strip():
        raise ValueError(f"{path}: set {field}.id to the model identifier.")
    return profile


def write_config(path: Path, cfg: dict) -> None:
    OmegaConf.save(OmegaConf.create(cfg), path, resolve=False)
