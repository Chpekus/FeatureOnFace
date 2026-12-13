"""Build reproducible accessory plans from configurable attributes and views."""

from __future__ import annotations

import random
import re
from collections import Counter

RECORD_FIELDS = {"id", "item_id", "view", "file_name", "reference_file", "status", "seed", "prompt", "description"}


def validate_accessory(spec: dict) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", spec["name"]):
        raise ValueError("accessory.name must be a lowercase filename prefix")
    attributes = spec["attributes"]
    if not isinstance(attributes, dict) or not attributes:
        raise ValueError("accessory.attributes must be a nonempty object")
    positions = {field: idx for idx, field in enumerate(attributes)}
    for field, values in attributes.items():
        if field in RECORD_FIELDS or not field.isidentifier():
            raise ValueError(f"Invalid accessory attribute: {field}")
        if not isinstance(values, (list, dict)) or not values or any(
            not isinstance(value, str) or not value for value in values
        ):
            raise ValueError(f"Empty or invalid choices for accessory attribute: {field}")
        if isinstance(values, dict) and any(not isinstance(label, str) or not label for label in values.values()):
            raise ValueError(f"Accessory attribute labels must be nonempty strings: {field}")
    templates = spec.get("metadata_templates", {})
    if not isinstance(templates, dict) or any(
        not isinstance(template, str) or not template.strip() for template in templates.values()
    ):
        raise ValueError("accessory.metadata_templates must map field names to nonempty strings")
    for field in templates:
        if field in RECORD_FIELDS or field in attributes or not field.isidentifier():
            raise ValueError(f"Invalid accessory metadata template: {field}")
    for rule in spec.get("rules", []):
        for conditions in (rule["when"], rule["allow"]):
            for field, values in conditions.items():
                if field not in attributes or not isinstance(values, list) or not values or any(
                    value not in attributes[field] for value in values
                ):
                    raise ValueError(f"Invalid accessory rule for {field}: {values}")
        for field in rule["allow"]:
            if any(positions[source] >= positions[field] for source in rule["when"]):
                raise ValueError(f"Rules for {field} must depend only on earlier accessory attributes")

    views = spec["views"]
    for view, settings in views.items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", view) or not settings["prompt"].strip():
            raise ValueError(f"Invalid accessory view: {view}")
    modes = spec["modes"]
    if spec["mode"] not in modes:
        raise ValueError(f"Unknown accessory mode {spec['mode']!r}. Available modes: {', '.join(modes)}")
    for mode, view_names in modes.items():
        if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", mode) or not isinstance(view_names, list)
                or not view_names or len(set(view_names)) != len(view_names)):
            raise ValueError(f"Invalid accessory mode: {mode}")
        earlier = set()
        for view in view_names:
            if view not in views:
                raise ValueError(f"Unknown view {view!r} in accessory mode {mode!r}")
            reference = views[view].get("reference_view")
            if reference is not None and reference not in earlier:
                raise ValueError(f"View {view!r} needs reference {reference!r} earlier in mode {mode!r}")
            earlier.add(view)


def make_accessory_plan(cfg: dict) -> list[dict]:
    spec = cfg["accessory"]
    rng = random.Random(cfg["dataset"]["seed"])
    attributes = spec["attributes"]
    metadata_templates = spec.get("metadata_templates", {})
    usage = {field: Counter() for field in attributes}
    view_names = spec["modes"][spec["mode"]]
    records = []
    for index in range(1, cfg["dataset"]["n"] + 1):
        params = {}
        context = {}
        for field, choices in attributes.items():
            allowed = list(choices)
            for rule in spec.get("rules", []):
                if field in rule["allow"] and all(
                    params[source] in values for source, values in rule["when"].items()
                ):
                    allowed = [value for value in allowed if value in rule["allow"][field]]
            if not allowed:
                raise ValueError(f"No compatible choices for {field} given {params}")
            least_used = min(usage[field][value] for value in allowed)
            value = rng.choice([value for value in allowed if usage[field][value] == least_used])
            usage[field][value] += 1
            params[field] = value
            context[field] = choices[value] if isinstance(choices, dict) else value

        try:
            context["description"] = spec["description"].format_map(context)
            prompts = {view: spec["views"][view]["prompt"].format_map(context) for view in view_names}
            metadata = {field: template.format_map(context) for field, template in metadata_templates.items()}
        except KeyError as exc:
            raise ValueError(f"Unknown accessory template placeholder: {exc}") from None
        item_id = f"{spec['name']}_{index:06d}"
        filenames = {view: f"images/{item_id}_{view}.png" for view in view_names}
        # Consume one seed per item so view selection cannot change the attribute sequence.
        item_seed = rng.randrange(2**31)
        for offset, view in enumerate(view_names):
            reference_view = spec["views"][view].get("reference_view")
            records.append({
                "id": f"{item_id}_{view}",
                "file_name": filenames[view],
                "item_id": item_id,
                "view": view,
                "reference_file": filenames.get(reference_view, ""),
                **params,
                **metadata,
                "seed": (item_seed + offset) % (2**31),
                "prompt": prompts[view],
            })
    return records
