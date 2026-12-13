"""Category templates and editable accessory manifests for Compose V2."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path, PureWindowsPath
from string import Formatter
from tempfile import NamedTemporaryFile

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from compose_prompt import kind_from_name, metadata_path
from composition_plan import IMAGE_TYPES, name_and_view

STANDARD_COLUMNS = ("file_name", "item_id", "view", "reference_kind")
BUILTIN_CATEGORIES = {
    "headwear": {
        "name": "Головной убор",
        "columns": ["model", "material", "color", "pattern", "decoration", "fit"],
        "template": (
            "Put the headwear from {image} on the subject's head. Use the mannequin as an accessory reference only. "
            "Preserve its shape, color, material, pattern and details. "
            "Model {model}, material {material}, color {color}, pattern {pattern}, decor {decoration}, fit {fit}."
        ),
    },
    "piercing": {
        "name": "Пирсинг",
        "columns": ["placement", "quantity", "shape", "metal_color", "material", "finish", "thickness",
                    "size", "tips", "decoration", "decoration_color", "symmetry"],
        "template": "Use {image} as the jewelry appearance reference. {jewelry_details} {piercing_placement}",
    },
    "eyewear": {
        "name": "Очки",
        "columns": ["eyewear_type", "lens_shape", "frame_construction", "frame_material",
                    "frame_color", "lens_finish", "appearance_description"],
        "template": (
            "Fit the glasses from {image} naturally over the eyes and on the nose bridge. Preserve their "
            "frame shape and material, color, lens shape and tint. {appearance_description} "
            "Lens shape {lens_shape}, frame {frame_construction}, frame color {frame_color}, lenses {lens_finish}."
        ),
    },
    "skin_feature": {
        "name": "Особенности тела",
        "columns": ["feature_type", "anatomical_region", "side", "shape", "color", "size_mm", "relief",
                    "edge", "orientation", "appearance_description", "placement_description"],
        "template": (
            "Use {image} as the appearance reference for one {feature_type}. "
            "Transfer the feature once to the main subject at the specified placement. "
            "{placement_description} {appearance_description} "
            "Match the skin texture, preserve the subject's identity and framing, and avoid mirroring the feature."
        ),
    },
    "face_tattoo": {
        "name": "Татуировка",
        "columns": ["tattoo_name", "anatomical_region", "side", "coverage_tier", "target_face_coverage_pct",
                    "style", "motif", "ink_color", "ink_density", "appearance_description", "placement_description"],
        "template": (
            "Use {image} as the reference for one tattoo. {tattoo_name} "
            "Apply it once at the specified placement. {placement_description} {appearance_description} "
            "Preserve the design, color, scale and orientation. Keep the subject's identity and framing."
        ),
    },
}


def template_fields(template: str) -> set[str]:
    fields = set()
    for _, field, spec, conversion in Formatter().parse(template):
        if field is not None:
            if not field.isidentifier() or spec or conversion:
                raise ValueError("Используй простые поля, например {color}.")
            fields.add(field)
    return fields


def atomic_text(path: Path, writer, *, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding=encoding, newline="", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            writer(handle)
            handle.close()
            os.replace(temp, path)
        finally:
            handle.close()
            temp.unlink(missing_ok=True)


def load_categories(path: Path) -> dict:
    if not path.is_file():
        path = path.with_suffix(".json")
        if not path.is_file():
            return BUILTIN_CATEGORIES.copy()
    if path.suffix == ".json":
        with path.open(encoding="utf-8") as file:
            custom = json.load(file)
    else:
        try:
            custom = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
        except OmegaConfBaseException as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(custom, dict):
        raise TypeError(f"Expected a mapping of categories in {path}")
    return {**BUILTIN_CATEGORIES, **custom}


def save_categories(path: Path, categories: dict) -> None:
    custom = {key: category for key, category in categories.items() if key not in BUILTIN_CATEGORIES}
    if path.suffix == ".json":
        atomic_text(path, lambda handle: json.dump(custom, handle, ensure_ascii=False, indent=2))
    else:
        atomic_text(path, lambda handle: OmegaConf.save(OmegaConf.create(custom), handle))


class AccessoryMetadata:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        nested = self.directory / "images"
        image_dir = nested if nested.is_dir() else self.directory
        self.images = sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.casefold() in IMAGE_TYPES)
        self.path = metadata_path(self.directory)
        if not self.path.is_file() and self.directory.name.casefold() == "images":
            self.path = self.directory.parent / "metadata.csv"
        self.snapshot = self.path.read_bytes() if self.path.is_file() else None
        self.rows = []
        self.columns = list(STANDARD_COLUMNS)
        if self.snapshot is not None:
            with self.path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                self.columns = list(dict.fromkeys(["file_name", *(reader.fieldnames or [])]))
                self.rows = list(reader)
        by_name = {}
        for row in self.rows:
            name = PureWindowsPath(row.get("file_name") or "").name.casefold()
            by_name.setdefault(name, row)
        self.image_rows = []
        for image in self.images:
            row = by_name.get(image.name.casefold())
            if row is None:
                item_id, view = name_and_view(image)
                row = {"file_name": image.relative_to(self.path.parent).as_posix(), "item_id": item_id, "view": view}
                self.rows.append(row)
            self.image_rows.append(row)

    def detect(self, categories: dict) -> str:
        kinds = {row.get("reference_kind") for row in self.rows} & categories.keys()
        if len(kinds) == 1:
            return next(iter(kinds))
        if len(kinds) > 1:
            return ""
        fields = set(self.columns)
        for kind, markers in (
            ("piercing", {"placement", "quantity"}),
            ("eyewear", {"lens_shape", "frame_color"}),
            ("face_tattoo", {"coverage_tier", "anatomical_region"}),
            ("skin_feature", {"feature_type", "anatomical_region"}),
            ("headwear", {"model", "pattern", "fit"}),
        ):
            if markers <= fields:
                return kind
        for name in (self.directory.name, self.directory.parent.name, *(image.stem for image in self.images[:8])):
            name = name.casefold()
            for kind in sorted(categories, key=len, reverse=True):
                if name == kind or name.startswith((f"{kind}_", f"{kind}-")):
                    return kind
            if name.startswith(("tattoo", "face_tattoo")):
                return "face_tattoo"
            if kind := kind_from_name(name):
                return kind
        return ""

    def apply_category(self, key: str) -> None:
        if "reference_kind" not in self.columns:
            self.columns.append("reference_kind")
        for row in self.rows:
            row["reference_kind"] = key

    def save(self) -> None:
        current = self.path.read_bytes() if self.path.is_file() else None
        if current != self.snapshot:
            raise ValueError("CSV изменился на диске. Открой папку заново перед сохранением.")

        def write(handle):
            writer = csv.DictWriter(handle, fieldnames=self.columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)

        atomic_text(self.path, write, encoding="utf-8-sig")
        self.snapshot = self.path.read_bytes()
