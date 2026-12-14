"""Use the same metadata prompts for Compose V2 preview and generation."""

from __future__ import annotations

import json
import random
import sys
from math import prod
from pathlib import Path
from pprint import pformat
from string import Formatter

from compose_prompt import (
    TASK_PROMPTS,
    ComposePrompt,
    anatomical_instruction,
    image_name,
    parse_quantity,
    quantity_constraints,
    remove_mismatched_piercing_clauses,
    task_prompt_parts,
    visual_description,
)
from compose_selection import run_selection, selection_records, variant_paths
from composition_plan import make_composition_plan
from generate_faces import (
    DEFAULT_CONFIG,
    composition_models,
    generate,
    validate_config,
    write_json_atomic,
    write_jsonl_atomic,
    write_manifest,
)
from piercing_placement import PLACEMENT_RULES


def literal(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


class MetadataPrompt(ComposePrompt):
    def __init__(self, request: dict):
        super().__init__(request.get("piercing_side", "auto"))
        self.task = request.get("task", "compose")
        if self.task != "compose" and self.task not in TASK_PROMPTS:
            raise ValueError(f"Неизвестный режим: {self.task}")
        self.categories = request["categories"]
        self.accessory_names = request.get("accessory_names") or []
        self.expression = ""

    def build_task(self, base: str, references: list[dict]) -> tuple[str, list[dict]]:
        blocks = [
            literal(block)
            for block in task_prompt_parts(self.task, base, references, self.accessory_names)
        ]
        template = "\n\n".join(blocks)
        lines = "\n    ".join(repr(line) for line in template.splitlines(keepends=True))
        self.expression = f"(\n    {lines}\n)"
        return template.format_map({}), []

    def build(self, base: str, references: list[dict], seed: int) -> tuple[str, list[dict]]:
        if self.task != "compose":
            return self.build_task(base, references)
        blocks = []
        placements = []
        values = {}
        image_kinds = {}
        piercing_references = 0
        next_index = 1
        side = random.Random(seed).choice(("left", "right")) if self.side == "auto" else self.side
        for ref_number, ref in enumerate(references, 1):
            labels = [image_name(index) for index in range(next_index, next_index + len(ref["frames"]))]
            next_index += len(labels)
            images = " and ".join(labels)
            if ref.get("role") == "anchor":
                image_kinds.update(dict.fromkeys(labels, "anchor"))
                blocks.append(literal(f"{labels[0]} is the main portrait. Preserve the subject and framing."))
                if len(labels) == 2:
                    blocks.append(literal(f"{labels[1]} is another view of the same subject."))
                continue

            detected, row = self.catalog.find(ref)
            key = ref.get("category") or row.get("reference_kind") or detected
            image_kinds.update(dict.fromkeys(labels, key))
            category = self.categories.get(key)
            if category is None:
                blocks.append(literal(f"Use {images} as an accessory appearance reference."))
            else:
                context = {**row, "image": images}
                if key == "piercing":
                    piercing_references += 1
                    place = row.get("placement", "").casefold()
                    if place and place not in PLACEMENT_RULES:
                        raise ValueError(f"{ref['item_id']}: неизвестное место пирсинга {place}.")
                    context["jewelry_details"] = visual_description(row)
                    context["piercing_placement"] = "Match the placement and number of pieces visible in the reference."
                    if place and row.get("quantity"):
                        quantity = parse_quantity(row["quantity"])
                        chosen = side if PLACEMENT_RULES[place]["sidedness"] == "single-sided" else None
                        context["piercing_placement"] = anatomical_instruction(place, quantity, chosen)
                        placements.append({
                            "item_id": row.get("item_id") or ref["item_id"], "images": labels,
                            "placement": place, "quantity": quantity, "side": chosen,
                            "viewer_side": {"left": "right", "right": "left"}.get(chosen),
                        })
                if key in {"skin_feature", "face_tattoo"} and not context.get("placement_description"):
                    context["placement_description"] = " ".join(
                        value for field in ("anatomical_region", "side") if (value := row.get(field))
                    ) or "Match the placement in the reference."
                if key == "skin_feature" and row.get("feature_type") == "scar" and not row.get("max_face_coverage_pct"):
                    context["appearance_description"] = (
                        f"{row.get('appearance_description', '')} Limit the scar to 20% of the full face skin area."
                    ).strip()

                block = []
                bound = {}
                for text, field, _, _ in Formatter().parse(category["template"]):
                    block.append(literal(text))
                    if field is not None:
                        if field not in bound:
                            name = field
                            while name in values:
                                name = f"source_{ref_number}_{name}"
                            bound[field] = name
                            values[name] = context.get(field, "")
                        block.append("{" + bound[field] + "}")
                blocks.append("".join(block))
            if len(labels) == 2:
                blocks.append(literal(f"{images} show two views of the same item. Use it once."))

        if placements:
            if any(item["placement"] == "ear" for item in placements):
                blocks.append("Keep the specified ear sufficiently visible to show the jewelry.")
            if len(placements) == piercing_references:
                blocks.append(literal(quantity_constraints(placements)))
        cleaned = remove_mismatched_piercing_clauses(base, image_kinds)
        if cleaned:
            blocks.insert(0, literal(cleaned))
        template = "\n\n".join(blocks)
        lines = "\n    ".join(repr(line) for line in template.splitlines(keepends=True))
        arguments = f"**{pformat(values, sort_dicts=False)}" if values else ""
        self.expression = f"(\n    {lines}\n).format({arguments})"
        return template.format_map(values), placements


def folder_config(request: dict, *, preview: bool) -> dict:
    sources = request["sources"]
    if len({source["directory"] for source in sources}) != len(sources):
        raise ValueError("Одна и та же папка указана несколько раз.")
    backend = request["backend"]
    cfg = {
        "dataset": {"n": 1 if preview else prod(source["count"] for source in sources),
                    "output_dir": request["output"], "seed": request["seed"]},
        "backend": backend,
        **composition_models(request.get("model_config", {})),
        "composition": {"sources": sources, "strategy": "cartesian", "prompt": request["prompt"],
                        "repeats": 1 if preview else request["repeats"], "categories": request["categories"],
                        "piercing_side": request.get("piercing_side", "auto")},
    }
    if backend == "minimax":
        cfg["api_model"] = {**DEFAULT_CONFIG["api_model"], **cfg["api_model"]}
    return cfg


def preview_expression(request: dict) -> str:
    builder = MetadataPrompt(request)
    if "sources" in request:
        make_composition_plan(folder_config(request, preview=True), builder)
    else:
        selection_records(request, [Path(request["output"]) / "preview.png"], builder)
    return builder.expression


def main() -> None:
    try:
        request = json.load(sys.stdin)
        builder = MetadataPrompt(request)
        if "sources" not in request:
            if len(run_selection(request, builder)) != len(variant_paths(Path(request["output"]), request["repeats"])):
                raise ValueError("Часть вариантов не сохранена. Подробности в журнале.")
            return
        cfg = folder_config(request, preview=False)
        validate_config(cfg)
        records = make_composition_plan(cfg, builder)
        output = Path(request["output"])
        output.mkdir(parents=True, exist_ok=False)
        write_jsonl_atomic(output / "plan.jsonl", records)
        write_json_atomic(output / "run_config.json", cfg)
        write_manifest(output, records)
        generate(cfg, output, records, checkpoint_every=1)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
