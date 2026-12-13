"""Build reference sets with one object from each source folder."""

from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import prod
from pathlib import Path, PureWindowsPath

from compose_prompt import ComposePrompt, metadata_path

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MINIMAX_REFERENCE_LIMIT = 16

VIEW_SUFFIX = re.compile(r"(.+?)[_-](front|angle[_-]?45|45deg|45)$", re.IGNORECASE)
VIEW_ORDER = {"front": 0, "angle45": 1}


@dataclass(frozen=True)
class ReferenceGroup:
    item_id: str
    frames: tuple[tuple[str, Path], ...]


def name_and_view(path: Path) -> tuple[str, str]:
    match = VIEW_SUFFIX.fullmatch(path.stem)
    if match:
        item_id, suffix = match.groups()
        return item_id, "front" if suffix.casefold() == "front" else "angle45"
    return path.stem, ""


def load_reference_groups(directory: Path) -> list[ReferenceGroup]:
    if not directory.is_dir():
        raise ValueError(f"Reference directory does not exist: {directory}")
    images_dir = directory / "images"
    if not images_dir.is_dir():
        images_dir = directory
    manifest = metadata_path(directory)

    images = {
        path.name: path.resolve()
        for path in sorted(images_dir.iterdir())
        if path.is_file() and path.suffix.casefold() in IMAGE_TYPES
    }
    planned = defaultdict(dict)
    if manifest.is_file():
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                item_id = (row.get("item_id") or "").strip()
                filename = PureWindowsPath((row.get("file_name") or "").strip()).name
                if item_id and Path(filename).suffix.casefold() in IMAGE_TYPES:
                    planned[item_id][filename] = (row.get("view") or "").strip() or name_and_view(Path(filename))[1]

    groups = []
    known_filenames = {filename for entries in planned.values() for filename in entries}
    for item_id, entries in planned.items():
        available = {}
        for filename, view in sorted(entries.items()):
            if filename in images:
                available.setdefault(view, images[filename])
        if VIEW_ORDER.keys() <= set(entries.values()):
            if VIEW_ORDER.keys() <= available.keys():
                frames = tuple((view, available[view]) for view in VIEW_ORDER)
                groups.append(ReferenceGroup(item_id, frames))
        elif available:
            view = min(available, key=lambda value: VIEW_ORDER.get(value, 2))
            groups.append(ReferenceGroup(item_id, ((view, available[view]),)))

    by_name = defaultdict(dict)
    for filename, path in images.items():
        if filename in known_filenames:
            continue
        item_id, view = name_and_view(Path(filename))
        if view:
            if view in by_name[item_id]:
                raise ValueError(f"Duplicate {view} view for {item_id} in {images_dir}")
            by_name[item_id][view] = path
        else:
            groups.append(ReferenceGroup(filename, (("", path),)))
    has_angle = any("angle45" in frames for frames in by_name.values())
    for item_id, frames in by_name.items():
        if "front" in frames and (not has_angle or "angle45" in frames):
            groups.append(ReferenceGroup(item_id, tuple(sorted(frames.items(), key=lambda frame: VIEW_ORDER[frame[0]]))))
    return sorted(groups, key=lambda group: (group.item_id, group.frames))


def make_composition_records(
    index: int, selection: list[tuple[dict, ReferenceGroup]], prompt: str, seed: int, backend: str,
    repeats: int, prompt_builder: ComposePrompt,
) -> list[dict]:
    references = []
    for source, group in selection:
        frames = [{"file_name": str(path), "view": view} for view, path in group.frames]
        reference = {"directory": source["directory"], "item_id": group.item_id, "frames": frames}
        role = source.get("role")
        if role:
            reference["role"] = role
        if "category" in source:
            reference["category"] = source["category"]
        references.append(reference)
    file_count = sum(len(ref["frames"]) for ref in references)
    if backend == "minimax" and file_count > MINIMAX_REFERENCE_LIMIT:
        raise ValueError(
            f"Reference set {index} contains {file_count} files. MiniMax accepts up to "
            f"{MINIMAX_REFERENCE_LIMIT} per request."
        )

    rendered_prompt, placements = prompt_builder.build(prompt, references, seed)
    records = []
    for offset in range(repeats):
        item_id = f"composition_{index + offset:06d}"
        records.append({
            "id": item_id,
            "file_name": f"images/{item_id}.png",
            "item_id": item_id,
            "view": "composition",
            "reference_groups": references,
            "piercing_placements": placements,
            "seed": (seed + offset) % (2**31),
            "prompt": rendered_prompt,
        })
    return records


def make_composition_plan(cfg: dict, prompt_builder: ComposePrompt | None = None) -> list[dict]:
    settings = cfg["composition"]
    rng = random.Random(cfg["dataset"]["seed"])
    sources = []
    for source in settings["sources"]:
        directory = Path(source["directory"])
        count = source["count"]
        groups = load_reference_groups(directory)
        if "selected_files" in source:
            selected = {Path(path) for path in source["selected_files"]}
            groups = [group for group in groups if all(path in selected for _, path in group.frames)]
            available_files = {path for group in groups for _, path in group.frames}
            if selected != available_files:
                raise ValueError(f"{directory}: выбранные файлы или ракурсы изменились. Проверь галочки в таблице.")
        if len(groups) < count:
            raise ValueError(f"{directory}: requested {count} reference objects, found {len(groups)} available")
        sources.append((source, rng.sample(groups, count)))

    count = cfg["dataset"]["n"]
    pools = [pool for _, pool in sources]
    if settings.get("strategy") == "cartesian":
        available = prod(map(len, pools))
        if count > available:
            raise ValueError(f"Requested {count} compositions, but the selected sources yield {available} unique sets.")
        # Vary the portrait fastest so shorter runs distribute the sets across portraits.
        selections = (groups[::-1] for groups in product(*reversed(pools)))
    else:
        selections = (tuple(pool[index % len(pool)] for pool in pools) for index in range(count))

    records = []
    repeats = settings.get("repeats", 1)
    if prompt_builder is None:
        prompt_builder = ComposePrompt(settings.get("piercing_side", "auto"), settings.get("use_accessory_prompt", False))
    for index, groups in zip(range(1, count + 1), selections):
        selection = [(source, group) for (source, _), group in zip(sources, groups)]
        records.extend(make_composition_records(
            (index - 1) * repeats + 1, selection, settings["prompt"], rng.randrange(2**31),
            cfg["backend"], repeats, prompt_builder,
        ))
    return records
