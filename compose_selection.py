"""Worker for the GUI's compositions from explicitly selected files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from compose_prompt import ComposePrompt
from composition_plan import (
    IMAGE_TYPES,
    VIEW_ORDER,
    ReferenceGroup,
    make_composition_records,
    name_and_view,
)
from generate_faces import DEFAULT_CONFIG, composition_models, generate, validate_config


def variant_paths(target: Path, repeats: int) -> list[Path]:
    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError("Укажи положительное число вариантов.")
    if repeats == 1:
        return [target]
    return [target.with_stem(f"{target.stem}_{index:03d}") for index in range(1, repeats + 1)]


def selection_records(request: dict, targets: list[Path], prompt_builder: ComposePrompt | None = None) -> list[dict]:
    prompt = request["prompt"].strip()
    if not prompt:
        raise ValueError("Введите промпт.")
    inputs = [("anchor", [request["portrait"]])]
    inputs.extend(("accessory", group) for group in request["accessories"])
    references = []
    seen = set()
    for role, filenames in inputs:
        if not 1 <= len(filenames) <= 2:
            raise ValueError("Для аксессуара можно выбрать одно фото или два ракурса.")
        paths = [Path(filename).resolve() for filename in filenames]
        for path in paths:
            if not path.is_file() or path.suffix.casefold() not in IMAGE_TYPES:
                raise ValueError(f"Файл изображения недоступен или имеет неподдерживаемый формат: {path}")
            if path in seen:
                raise ValueError(f"Файл выбран дважды: {path.name}")
            seen.add(path)
        frames = [(name_and_view(path)[1], path) for path in paths]
        frames.sort(key=lambda frame: VIEW_ORDER.get(frame[0], 2))
        source = {"directory": str(paths[0].parent), "role": role}
        references.append((source, ReferenceGroup(paths[0].stem, tuple(frames))))
    if prompt_builder is None:
        prompt_builder = ComposePrompt(request.get("piercing_side", "auto"), request.get("use_accessory_prompt", False))
    records = make_composition_records(1, references, prompt, request["seed"], request["backend"],
                                       len(targets), prompt_builder)
    for target, record in zip(targets, records):
        record["file_name"] = str(target.resolve())
    return records


def run_selection(request: dict, prompt_builder: ComposePrompt | None = None) -> list[Path]:
    targets = variant_paths(Path(request["output"]), request.get("repeats", 1))
    records = selection_records(request, targets, prompt_builder)
    scratch = Path(request["scratch"])
    cfg = {
        "dataset": {"n": len(records), "output_dir": str(scratch), "seed": request["seed"]},
        "backend": request["backend"],
        **composition_models(request.get("model_config", {})),
        "composition": {"sources": []},
    }
    if cfg["backend"] == "minimax":
        cfg["api_model"] = {**DEFAULT_CONFIG["api_model"], **cfg["api_model"]}
    validate_config(cfg)
    existing = next((target for target in targets if target.exists()), None)
    if existing is not None:
        raise ValueError(f"Файл уже существует: {existing.name}")
    generate(cfg, scratch, records, checkpoint_every=1, image_temp_dir=scratch)
    return [target for target in targets if target.is_file()]


def main() -> None:
    try:
        request = json.load(sys.stdin)
        results = run_selection(request)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    for target in results:
        print(f"Готовый PNG: {target}", flush=True)
    repeats = request.get("repeats", 1)
    if len(results) != repeats:
        raise SystemExit(f"Сохранено {len(results)} из {repeats}. Подробности в журнале выше.")


if __name__ == "__main__":
    main()
