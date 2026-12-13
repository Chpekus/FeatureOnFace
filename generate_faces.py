"""Synthetic portraits, accessories and compositions with FLUX.2 Klein 4B or MiniMax H3 Image.

Usage:
    python generate_faces.py --write-default-config
    python generate_faces.py --config configs/face_dataset_config.yaml --dry-run
    python generate_faces.py --config configs/headwear_dataset_config.yaml --mode mannequin-pair
    python generate_faces.py --mode compose --anchor faces_260_minimax 2 --source headwear_10_minimax_pair 5

Dry runs compose a Hydra config without loading the generation models.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import random
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
from itertools import cycle
from math import prod
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from accessory_plan import make_accessory_plan, validate_accessory
from compose_prompt import DEFAULT_PROMPT, PIERCING_SIDES
from composition_plan import (
    IMAGE_TYPES,
    MINIMAX_REFERENCE_LIMIT,
    make_composition_plan,
)
from project_config import (
    CONFIG_DIR,
    MODEL_DIR,
    load_config,
    load_model_profile,
    write_config,
)

PORTRAIT_POSTPROCESS = {"passport_crop": True, "haar_check": True}
FACE_CONFIG_NAME = "face_dataset_config.yaml"

DEFAULT_ETHNICITIES = [
    "Russian", "Belarusian", "Ukrainian", "Polish", "Volga Tatar", "Udmurt",
    "Chuvash", "Bashkir", "Mari", "Erzya", "Moksha", "Komi", "Komi-Permyak",
    "Karelian", "Vepsian",
]


DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": {"n": 120, "output_dir": "faces_dataset", "seed": 20261117},
    "backend": "minimax",
    "postprocess": PORTRAIT_POSTPROCESS,
    "model": {
        "id": "black-forest-labs/FLUX.2-klein-4B",
        "width": 768,
        "height": 992,
        "steps": 4,
        "guidance_scale": 1.0,
        "quantize_4bit": True,
        "cpu_offload": True,
        "local_files_only": True,
        "max_attempts": 3,
    },
    "api_model": {
        "id": "minimax-h3-image",
        "base_url": "https://api.ai.nsc.ru/v1",
        "api_key_env": "LITELLM_API_KEY",
        "timeout_seconds": 120,
        "size": "768x992",
        "max_attempts": 3,
    },
    "demographics": {
        "sexes": {"male": "man", "female": "woman"},
        "ethnicities": DEFAULT_ETHNICITIES,
        "age_groups": [
            {"label": "18-24", "min": 18, "max": 24},
            {"label": "25-34", "min": 25, "max": 34},
            {"label": "35-44", "min": 35, "max": 44},
            {"label": "45-54", "min": 45, "max": 54},
            {"label": "55-64", "min": 55, "max": 64},
            {"label": "65-79", "min": 65, "max": 79},
        ],
    },
    "appearance": {
        "hair_style_by_sex": {
            "male": [
                "classic short scissor cut", "short hair with a simple side part",
                "even-length buzz cut", "short crew cut with evenly clipped sides",
                "short hair combed forward with a simple fringe", "neatly trimmed short curly hair",
            ],
            "female": [
                "classic chin-length bob", "shoulder-length straight hair with a center part",
                "shoulder-length hair with straight bangs", "hair tied in a low ponytail",
                "hair gathered into a simple low bun", "single braid tucked behind one shoulder",
                "short haircut with a side part", "loosely worn shoulder-length wavy hair",
            ],
        },
        "hair_color": [
            "black", "dark brown", "light brown", "blond", "auburn", "gray", "silver",
        ],
        "face_shape": ["oval", "round", "square", "oblong", "heart-shaped", "diamond-shaped"],
        "eye_color": ["dark brown", "brown", "hazel", "green", "blue", "gray"],
        "glasses": ["no glasses", "no glasses", "no glasses", "thin-framed clear eyeglasses"],
        "expression": ["neutral expression"],
        "facial_hair_by_sex": {
            "male": [
                "clean-shaven", "clean-shaven", "light stubble", "short neat beard",
                "neatly trimmed mustache", "short beard and mustache",
            ],
            "female": ["no facial hair"],
        },
    },
    "prompt": {
        "prefix": "Studio ID headshot of one fictional person. ",
        "suffix": (
            "Vertical head-and-shoulders portrait, centered, facing the camera, mouth closed, both eyes open. "
            "Plain dark shirt, even lighting, natural skin texture. Seamless pure white background fills the frame "
            "to all four edges. Show the entire hairstyle and upper shoulders, with empty white space above and "
            "on both sides of the head. No hat, glasses, shadows, borders, markings or text."
        ),
    },
}

CSV_FIELDS = [
    "id", "file_name", "status", "sex", "age_group", "age", "hair_style",
    "hair_color", "face_shape", "eye_color", "ethnicity",
    "expression", "facial_hair", "seed", "prompt",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", type=Path, help="Config file (default: configs/face_dataset_config.yaml)")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help="Apply a Hydra override")
    parser.add_argument("--model-profile", type=Path, help="Model profile YAML path or name in configs/models")
    parser.add_argument("--write-default-config", action="store_true", help="Write an editable example config and exit")
    parser.add_argument("--n", type=int, help="Override dataset.n")
    parser.add_argument("--out", type=Path, help="Override dataset.output_dir")
    parser.add_argument("--seed", type=int, help="Override dataset.seed")
    parser.add_argument("--steps", type=int, help="Override local FLUX model.steps")
    parser.add_argument("--backend", choices=("flux", "minimax"), help="Override the generation backend")
    parser.add_argument("--mode", help="Set an accessory mode or compose")
    parser.add_argument("--anchor", nargs=2, metavar=("DIRECTORY", "COUNT"),
                        help="Select the main portraits for compose mode from DIRECTORY")
    parser.add_argument("--source", action="append", nargs=2, metavar=("DIRECTORY", "COUNT"),
                        help="Select a pool of COUNT objects from DIRECTORY. Each composition uses one per source.")
    parser.add_argument("--prompt", help="Text instructions for compose mode")
    parser.add_argument("--repeats", type=int, help="Number of images to generate per reference set in compose mode")
    parser.add_argument("--piercing-side", choices=PIERCING_SIDES,
                        help="Override the subject's side for single-sided piercing references")
    parser.add_argument("--use-accessory-prompt", action="store_true",
                        help="Include visual-only details from the accessory prompt in metadata.csv")
    parser.add_argument("--env-file", type=Path, help="Read the API key from this .env file if absent from the environment")
    parser.add_argument("--dry-run", action="store_true", help="Create the full balanced plan without rendering")
    parser.add_argument("--checkpoint-every", type=int, default=10, help="Update metadata CSV every K images")
    return parser.parse_args()


def write_json_atomic(path: Path, data: Any) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(temp, path)


def write_jsonl_atomic(path: Path, records: list[dict]) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_api_model(model: dict) -> None:
    url = urlsplit(model["base_url"])
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError("api_model.base_url must be an HTTPS URL without credentials, a query or a fragment")
    if not model["id"].strip() or not model["api_key_env"].strip():
        raise ValueError("Set api_model.id and api_model.api_key_env")
    if not isinstance(model["timeout_seconds"], (int, float)) or not 0 < model["timeout_seconds"] < float("inf"):
        raise ValueError("api_model.timeout_seconds must be positive and finite")
    if not isinstance(model["size"], str) or not model["size"].strip():
        raise ValueError("Set api_model.size to an image size such as 768x992")
    if "edit_id" in model and (not isinstance(model["edit_id"], str) or not model["edit_id"].strip()):
        raise ValueError("api_model.edit_id must be a nonempty model name")


def postprocess_options(cfg: dict) -> dict[str, Any]:
    defaults = {key: "accessory" not in cfg and "composition" not in cfg for key in PORTRAIT_POSTPROCESS}
    return {**defaults, **cfg.get("postprocess", {})}


def validate_config(cfg: dict) -> None:
    ds = cfg["dataset"]
    if not isinstance(ds["n"], int) or ds["n"] < 1:
        raise ValueError("dataset.n must be a positive integer")
    if not isinstance(ds["seed"], int) or ds["seed"] < 0:
        raise ValueError("dataset.seed must be a non-negative integer")
    backend = cfg.get("backend", "flux")
    if backend == "flux":
        model_path = "model"
        model = cfg[model_path]
        if model["width"] < 256 or model["height"] < 256 or model["width"] % 16 or model["height"] % 16:
            raise ValueError("width and height must be >=256 and divisible by 16")
        if model["steps"] < 1 or model["guidance_scale"] < 0:
            raise ValueError("steps must be >=1; guidance_scale must be >=0")
    elif backend == "minimax":
        model_path = "api_model"
        model = cfg[model_path]
        validate_api_model(model)
    else:
        raise ValueError("backend must be flux or minimax")
    max_attempts = model.get("max_attempts", 3)
    if not isinstance(max_attempts, int) or not 1 <= max_attempts <= 10:
        raise ValueError(f"{model_path}.max_attempts must be between 1 and 10")
    postprocess = cfg.get("postprocess", {})
    if not isinstance(postprocess, dict) or postprocess.keys() - (PORTRAIT_POSTPROCESS.keys() | {"output_size"}):
        raise ValueError("postprocess accepts passport_crop, haar_check and output_size options")
    if any(not isinstance(postprocess[key], bool) for key in PORTRAIT_POSTPROCESS.keys() & postprocess.keys()):
        raise ValueError("postprocess.passport_crop and postprocess.haar_check must be booleans")
    if "output_size" in postprocess:
        size = postprocess["output_size"]
        if not isinstance(size, list) or len(size) != 2 or any(type(side) is not int or side < 1 for side in size):
            raise ValueError("postprocess.output_size must contain two positive integers, [width, height]")
    if "accessory" in cfg:
        validate_accessory(cfg["accessory"])
        return
    if "composition" in cfg:
        repeats = cfg["composition"].get("repeats", 1)
        if not isinstance(repeats, int) or repeats < 1:
            raise ValueError("--repeats must be a positive integer")
        return

    demos, appearance = cfg["demographics"], cfg["appearance"]
    if not demos["sexes"] or not demos["age_groups"]:
        raise ValueError("sexes and age_groups must be nonempty")
    ethnicities = demos.get("ethnicities", DEFAULT_ETHNICITIES)
    if (not isinstance(ethnicities, list) or not ethnicities
            or any(not isinstance(value, str) or not value.strip() for value in ethnicities)):
        raise ValueError("demographics.ethnicities must be a nonempty list of names")
    if "hair_style" not in appearance and "hair_style_by_sex" not in appearance:
        raise ValueError("Set appearance.hair_style or appearance.hair_style_by_sex")
    labels = set()
    intervals = []
    for age_group in demos["age_groups"]:
        lo, hi, label = age_group["min"], age_group["max"], age_group["label"]
        if not isinstance(lo, int) or not isinstance(hi, int) or lo < 18 or lo > hi:
            raise ValueError("Age group must have integer min/max, min >=18, min <= max")
        if label in labels:
            raise ValueError(f"Duplicate age group: {label}")
        labels.add(label)
        intervals.append((lo, hi))
    for i, (lo, hi) in enumerate(intervals):
        for other_lo, other_hi in intervals[:i]:
            if max(lo, other_lo) <= min(hi, other_hi):
                raise ValueError("Age groups must not overlap")
    for field, choices in appearance.items():
        if field == "skin_tone":
            continue
        if field in {"facial_hair_by_sex", "hair_style_by_sex"}:
            if not isinstance(choices, dict):
                raise ValueError(f"appearance.{field} must map sex to lists of choices")
            for sex in demos["sexes"]:
                if not isinstance(choices.get(sex), list) or not choices[sex]:
                    raise ValueError(f"appearance.{field} has no choices for {sex}")
        elif not isinstance(choices, list) or not choices:
            raise ValueError(f"appearance.{field} must be a nonempty list")


def build_quotas(cfg: dict, rng: random.Random) -> dict[tuple[str, str], int]:
    """Minimize cell, sex and age-group count differences for arbitrary N."""
    sexes = list(cfg["demographics"]["sexes"])
    ages = [x["label"] for x in cfg["demographics"]["age_groups"]]
    cells = [(sex, age) for sex in sexes for age in ages]
    n = cfg["dataset"]["n"]
    base, remainder = divmod(n, len(cells))
    quota = {cell: base for cell in cells}
    sex_counts = Counter({sex: base * len(ages) for sex in sexes})
    age_counts = Counter({age: base * len(sexes) for age in ages})
    candidates = cells.copy()
    rng.shuffle(candidates)
    # Increment at most once per cell, giving all joint strata counts floor/ceil(N/C).
    for _ in range(remainder):
        cell = min(
            candidates,
            key=lambda c: (
                sex_counts[c[0]],
                age_counts[c[1]],
                # independent per-cell shuffle already establishes random tie-break
                candidates.index(c),
            ),
        )
        quota[cell] += 1
        sex_counts[cell[0]] += 1
        age_counts[cell[1]] += 1
        candidates.remove(cell)
    return quota


def make_balanced_values(choices: list[str], amount: int, rng: random.Random) -> list[str]:
    """Choose every value about equally often within an age×sex cell."""
    values = [choices[i % len(choices)] for i in range(amount)]
    rng.shuffle(values)
    return values


def build_prompt(cfg: dict, rec: dict) -> str:
    sex_label = cfg["demographics"]["sexes"][rec["sex"]]
    face_article = "an" if rec["face_shape"][0].lower() in "aeiou" else "a"
    hair_details = rec["hair_style"]
    hair_color = rec["hair_color"]
    facial_hair = rec["facial_hair"]
    color_note = ""
    if hair_color != "no visible scalp hair":
        hair_details += f" in {hair_color} color"
        if facial_hair.strip().lower() not in {"clean-shaven", "no facial hair"}:
            color_note = "Any visible beard, mustache or stubble should match the scalp hair color naturally. "
    face_details = (
        f"A {rec['age']}-year-old {sex_label} of {rec['ethnicity']} ethnicity, with "
        f"{face_article} {rec['face_shape']} face, {rec['eye_color']} eyes, "
        f"{hair_details}, {facial_hair}, {rec['expression']}. "
    )
    return cfg["prompt"]["prefix"] + face_details + color_note + cfg["prompt"]["suffix"]


def make_plan(cfg: dict) -> list[dict]:
    rng = random.Random(cfg["dataset"]["seed"])
    quotas = build_quotas(cfg, rng)
    age_map = {x["label"]: x for x in cfg["demographics"]["age_groups"]}
    appearance = cfg["appearance"]
    ethnicity_choices = list(cfg["demographics"].get("ethnicities", DEFAULT_ETHNICITIES))
    rng.shuffle(ethnicity_choices)
    ethnicities = cycle(ethnicity_choices)
    recs = []
    for (sex, age_group), count in quotas.items():
        if count == 0:
            continue
        properties = {}
        for field, choices in appearance.items():
            if field == "skin_tone" or (field == "hair_style" and "hair_style_by_sex" in appearance):
                continue
            if field in {"facial_hair_by_sex", "hair_style_by_sex"}:
                choices = choices[sex]
                field = field.removesuffix("_by_sex")
            properties[field] = make_balanced_values(choices, count, rng)
        interval = age_map[age_group]
        for j in range(count):
            rec = {
                "sex": sex,
                "age_group": age_group,
                "age": rng.randint(interval["min"], interval["max"]),
                "ethnicity": next(ethnicities),
                **{field: values[j] for field, values in properties.items()},
                "seed": rng.randrange(0, 2**31),
            }
            # Avoid nonsensical hair colors if user adds 'bald' to config.
            if "bald" in rec["hair_style"].lower() or "shaved head" in rec["hair_style"].lower():
                rec["hair_color"] = "no visible scalp hair"
            recs.append(rec)
    rng.shuffle(recs)
    for idx, rec in enumerate(recs, 1):
        rec["id"] = f"person_{idx:06d}"
        rec["file_name"] = f"images/{rec['id']}.png"
        rec["prompt"] = build_prompt(cfg, rec)
    assert len(recs) == cfg["dataset"]["n"]
    return recs


def write_manifest(output_dir: Path, recs: list[dict]) -> None:
    """Status comes from files, so interrupted jobs can always be resumed."""
    path = output_dir / "metadata.csv"
    tmp = path.with_name(path.name + ".tmp")
    fields = CSV_FIELDS
    if recs and "item_id" in recs[0]:
        standard_fields = ["id", "item_id", "file_name", "status"]
        fields = [*standard_fields, *(key for key in recs[0] if key not in standard_fields)]
    elif recs and "skin_tone" in recs[0] and "ethnicity" not in recs[0]:
        # Keep the schema of an existing immutable plan when resuming it.
        fields = ["skin_tone" if field == "ethnicity" else field for field in CSV_FIELDS]
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for rec in recs:
            row = {**rec, "status": "generated" if (output_dir / rec["file_name"]).is_file() else "pending"}
            for field in ("reference_groups", "piercing_placements"):
                if field in row:
                    row[field] = json.dumps(row[field], ensure_ascii=False)
            writer.writerow(row)
    os.replace(tmp, path)


def report(output_dir: Path, recs: list[dict], cfg: dict) -> None:
    if "composition" in cfg:
        generated = sum((output_dir / rec["file_name"]).is_file() for rec in recs)
        print(f"Mode: compose. Outputs: {generated}/{len(recs)}")
        for source in cfg["composition"]["sources"]:
            role = f" ({source['role']})" if "role" in source else ""
            print(f"  {source['directory']}{role}: {source['count']} objects in pool, one per output")
        counts = [sum(len(group["frames"]) for group in rec["reference_groups"]) for rec in recs]
        if counts:
            file_counts = str(counts[0]) if min(counts) == max(counts) else f"{min(counts)}-{max(counts)}"
            print(f"  Reference files per output: {file_counts}")
        print(f"Files: {output_dir.resolve()}")
        return
    if "accessory" in cfg:
        planned = Counter(r["view"] for r in recs)
        actual = Counter(r["view"] for r in recs if (output_dir / r["file_name"]).is_file())
        print(f"Mode: {cfg['accessory']['mode']}. Items: {cfg['dataset']['n']}")
        for view, count in planned.items():
            print(f"  {view}: {actual[view]}/{count} images")
        print(f"Files: {output_dir.resolve()}")
        return
    sexes = list(cfg["demographics"]["sexes"])
    ages = [a["label"] for a in cfg["demographics"]["age_groups"]]
    planned = Counter((r["sex"], r["age_group"]) for r in recs)
    actual = Counter((r["sex"], r["age_group"]) for r in recs if (output_dir / r["file_name"]).is_file())
    print("\nBalance: generated/planned for each sex x age_group")
    print(f"{'sex':<14}" + "".join(f"{age:>12}" for age in ages) + f"{'TOTAL':>12}")
    for sex in sexes:
        row = f"{sex:<14}"
        for age in ages:
            key = (sex, age)
            row += f"{actual[key]}/{planned[key]}".rjust(12)
        sex_actual = sum(actual[(sex, age)] for age in ages)
        sex_planned = sum(planned[(sex, age)] for age in ages)
        print(row + f"{sex_actual}/{sex_planned}".rjust(12))
    print(f"TOTAL: {sum(actual.values())}/{len(recs)}")
    print(f"Files: {output_dir.resolve()}")


def report_ethnicities(recs: list[dict], cfg: dict) -> None:
    counts = Counter(rec.get("ethnicity") for rec in recs)
    print("\nPlanned portraits by ethnicity")
    if counts[None] == len(recs):
        print("Ethnicity data is unavailable in this plan.")
        return

    configured = cfg["demographics"].get("ethnicities", DEFAULT_ETHNICITIES)
    groups = dict.fromkeys([*configured, *counts])
    width = max(12, max(len(group or "Unspecified") for group in groups))
    print(f"{'ethnicity':<{width}}  {'planned':>7}  {'share':>6}")
    for group in groups:
        count = counts[group]
        print(f"{group or 'Unspecified':<{width}}  {count:>7}  {count / len(recs):>6.1%}")


def load_pipeline(cfg: dict):
    """Keep the user's 4-bit bitsandbytes / CPU-offload loading approach."""
    try:
        import torch
        from diffusers import DiffusionPipeline
        from diffusers.quantizers import PipelineQuantizationConfig
    except ImportError as exc:
        raise RuntimeError(
            "Required for rendering: torch, diffusers with Flux2KleinPipeline, "
            "transformers, accelerate, bitsandbytes (when quantization is enabled)."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-capable GPU is required for this configuration.")
    dtype = torch.bfloat16
    print(f"Using dtype={dtype}, 4-bit={cfg['model']['quantize_4bit']}")
    kwargs = {"torch_dtype": dtype, "local_files_only": cfg["model"].get("local_files_only", True)}
    if cfg["model"]["quantize_4bit"]:
        kwargs["quantization_config"] = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": dtype,
            },
            components_to_quantize=["transformer", "text_encoder"],
        )
    pipe = DiffusionPipeline.from_pretrained(cfg["model"]["id"], **kwargs)
    if cfg["model"]["cpu_offload"]:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    if getattr(pipe, "vae", None) is not None:
        try:
            pipe.vae.enable_tiling()
        except (AttributeError, NotImplementedError):
            pass
    return pipe, torch


class NoAPIRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def encode_image_edit(payload: dict, references: list[Path]) -> tuple[bytes, str]:
    if len(references) > MINIMAX_REFERENCE_LIMIT:
        raise ValueError(f"MiniMax accepts up to {MINIMAX_REFERENCE_LIMIT} reference files.")
    max_size = 64 * 1024 * 1024
    if sum(path.stat().st_size for path in references) >= max_size:
        raise ValueError("MiniMax reference uploads must fit in a 64 MiB request.")
    boundary = uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in payload.items()
    ]
    for index, reference in enumerate(references, 1):
        suffix = reference.suffix.casefold()
        content_type = IMAGE_TYPES.get(suffix)
        if content_type is None:
            raise ValueError(f"Unsupported reference image type: {reference.name}")
        parts.extend([
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="reference_{index}{suffix}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("ascii"),
            reference.read_bytes(),
            b"\r\n",
        ])
    parts.append(f"--{boundary}--\r\n".encode("ascii"))
    body = b"".join(parts)
    if len(body) > max_size:
        raise ValueError("MiniMax reference uploads must fit in a 64 MiB request.")
    return body, f"multipart/form-data; boundary={boundary}"


def load_api_renderer(model: dict, env_file: Path | None):
    """Use the MVPDocGen Bearer-key convention against LiteLLM's image endpoint."""
    from PIL import Image

    key_name = model["api_key_env"]
    key = os.environ.get(key_name)
    env_file = env_file if env_file is not None else Path(__file__).resolve().with_name(".env")
    if key is None and env_file.is_file():
        from dotenv import dotenv_values

        key = dotenv_values(env_file, encoding="utf-8-sig").get(key_name)
    key = (key or "").strip()
    if not key:
        raise ValueError(f"Set {key_name} in the environment or in {env_file}")

    endpoint = model["base_url"].rstrip("/") + "/images"
    timeout = model["timeout_seconds"]
    opener = build_opener(NoAPIRedirect())

    def render(prompt: str, reference: Path | list[Path] | None = None):
        payload = {
            "model": model["id"],
            "prompt": prompt,
            "n": 1,
            "size": model["size"],
            "response_format": "b64_json",
        }
        if reference is None:
            route = "generations"
            body = json.dumps(payload).encode("utf-8")
            content_type = "application/json"
        else:
            route = "edits"
            payload["model"] = model.get("edit_id", model["id"])
            references = [reference] if isinstance(reference, Path) else reference
            body, content_type = encode_image_edit(payload, references)
        request = Request(
            f"{endpoint}/{route}", data=body, method="POST",
            headers={"Authorization": f"Bearer {key}", "Content-Type": content_type},
        )
        try:
            with opener.open(request, timeout=timeout) as response:
                item = json.load(response)["data"][0]
        except HTTPError as exc:
            raise RuntimeError(f"MiniMax /images/{route} returned HTTP {exc.code}") from None
        except (URLError, OSError):
            raise RuntimeError("MiniMax image API connection failed or timed out") from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise RuntimeError("MiniMax image API returned an invalid image response") from None

        try:
            if item.get("b64_json"):
                data = base64.b64decode(item["b64_json"], validate=True)
            else:
                url = urlsplit(item["url"])
                if url.scheme != "https" or not url.hostname or url.username is not None:
                    raise ValueError("Expected an HTTPS image URL")
                # The returned image may be hosted outside the gateway. Send no API credentials.
                with opener.open(Request(item["url"]), timeout=timeout) as response:
                    data = response.read()
            with Image.open(BytesIO(data)) as image:
                return image.convert("RGB")
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            raise RuntimeError("Could not decode or download the MiniMax image") from None

    return render


def passport_crop(image):
    """Match MVPDocGen: center crop to 35:45 and resize to 700 x 900."""
    from PIL import Image
    width, height = image.size
    if width / height > 35 / 45:
        new_width = round(height * 35 / 45)
        left = (width - new_width) // 2
        image = image.crop((left, 0, left + new_width, height))
    else:
        new_height = round(width / (35 / 45))
        top = (height - new_height) // 2
        image = image.crop((0, top, width, top + new_height))
    return image.resize((700, 900), Image.Resampling.LANCZOS).convert("RGB")


def load_portrait_detector():
    import cv2

    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        raise RuntimeError('The portrait check requires OpenCV 4. Install "opencv-python>=4.8,<5".')
    model_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
    detector = cv2.CascadeClassifier(str(model_path))
    if detector.empty():
        raise RuntimeError(f"Could not load the OpenCV face detector: {model_path}")
    return detector


def plausible_portrait(image, detector=None):
    """Use the same face position and background checks as MVPDocGen."""
    import cv2
    import numpy as np

    if detector is None:
        detector = load_portrait_detector()
    pixels = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4,
                                      minSize=(round(pixels.shape[1] * .16),) * 2)
    h, w = pixels.shape[:2]
    top = pixels[:max(1, round(.06 * h))]
    if float(top.mean()) < 160 or float(top.std()) > 25:
        return False
    return any(.12 * w < x < .55 * w and .15 * h < y < .55 * h
               and .2 * w < fw < .7 * w and x + fw < .9 * w
               for x, y, fw, fh in faces)


def generate(
    cfg: dict, output_dir: Path, recs: list[dict], checkpoint_every: int,
    env_file: Path | None = None, *, image_temp_dir: Path | None = None,
) -> None:
    for rec in recs:
        reference = rec.get("reference_file")
        if reference and (output_dir / rec["file_name"]).is_file() and not (output_dir / reference).is_file():
            raise ValueError(f"{rec['file_name']} has lost its reference {reference}. Restore the reference "
                             "or move the dependent image aside before resuming.")
    if all((output_dir / rec["file_name"]).is_file() for rec in recs):
        print("All planned images already exist.")
        return
    options = postprocess_options(cfg)
    detector = load_portrait_detector() if options["haar_check"] else None
    if cfg.get("backend", "flux") == "minimax":
        model = cfg["api_model"]
        render_api = load_api_renderer(model, env_file)
        pipe, torch = None, None
    else:
        model = cfg["model"]
        render_api = None
        pipe, torch = load_pipeline(cfg)
    max_attempts = model.get("max_attempts", 3)
    errors_path = output_dir / "errors.jsonl"
    created, skipped, errors = 0, 0, 0
    try:
        for idx, rec in enumerate(recs, 1):
            image_path = output_dir / rec["file_name"]
            if image_path.is_file():
                skipped += 1
                continue
            temp_path = (image_temp_dir or image_path.parent) / (image_path.name + ".tmp")
            detail = rec["view"] if "view" in rec else f"{rec['sex']} {rec['age_group']}"
            print(f"[{idx}/{len(recs)}] {rec['id']} | {detail} | seed={rec['seed']}", flush=True)
            started = perf_counter()
            try:
                references = [
                    Path(frame["file_name"])
                    for group in rec.get("reference_groups", [])
                    for frame in group["frames"]
                ]
                if rec.get("reference_file"):
                    references.append(output_dir / rec["reference_file"])
                flux_inputs = {}
                for reference in references:
                    if not reference.is_file():
                        raise FileNotFoundError(f"Reference image is missing: {reference}")
                if references and render_api is None:
                    from PIL import Image, ImageOps

                    source_images = []
                    for reference in references:
                        with Image.open(reference) as source:
                            source_images.append(ImageOps.exif_transpose(source).convert("RGB"))
                    flux_inputs["image"] = source_images[0] if len(source_images) == 1 else source_images
                image = None
                for attempt in range(max_attempts):
                    if render_api is not None:
                        if references:
                            candidate = render_api(rec["prompt"], references[0] if len(references) == 1 else references)
                        else:
                            candidate = render_api(rec["prompt"])
                    else:
                        attempt_seed = (rec["seed"] + attempt) % (2**32)
                        generator = torch.Generator(device="cuda").manual_seed(attempt_seed)
                        with torch.inference_mode():
                            candidate = pipe(
                                prompt=rec["prompt"],
                                width=model["width"],
                                height=model["height"],
                                num_inference_steps=model["steps"],
                                guidance_scale=model["guidance_scale"],
                                generator=generator,
                                **flux_inputs,
                            ).images[0]
                    if options["passport_crop"]:
                        candidate = passport_crop(candidate)
                    if not options["haar_check"] or plausible_portrait(candidate, detector):
                        image = candidate
                        break
                if image is None:
                    raise RuntimeError(f"No plausible centered face after {max_attempts} attempts")
                if size := options.get("output_size"):
                    from PIL import Image, ImageOps

                    image = ImageOps.pad(image, tuple(size), method=Image.Resampling.LANCZOS, color="white")
                image_path.parent.mkdir(parents=True, exist_ok=True)
                if "piercing_placements" in rec:
                    from PIL.PngImagePlugin import PngInfo

                    metadata = PngInfo()
                    metadata.add_itxt("prompt", rec["prompt"])
                    metadata.add_itxt("piercing_placements", json.dumps(rec["piercing_placements"], ensure_ascii=False))
                    image.save(temp_path, format="PNG", pnginfo=metadata)
                else:
                    image.save(temp_path, format="PNG")
                os.replace(temp_path, image_path)
                created += 1
                print(f"[{idx}/{len(recs)}] {rec['id']} | saved in {perf_counter() - started:.2f} s", flush=True)
            except Exception as exc:
                errors += 1
                temp_path.unlink(missing_ok=True)
                with errors_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "time": datetime.now(timezone.utc).isoformat(),
                        "id": rec["id"], "error": str(exc),
                    }, ensure_ascii=False) + "\n")
                print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"[{idx}/{len(recs)}] {rec['id']} | failed in {perf_counter() - started:.2f} s", flush=True)
            if (created + errors) % checkpoint_every == 0:
                write_manifest(output_dir, recs)
    finally:
        del pipe
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        write_manifest(output_dir, recs)
        print(f"\nIn this run: created={created}, already_present={skipped}, failed={errors}")
        report(output_dir, recs, cfg)


def composition_models(model_config: dict) -> dict:
    return {
        "model": {**DEFAULT_CONFIG["model"], "width": 1024, "height": 1024, **model_config.get("model", {})},
        "api_model": {"size": "1024x1024", "timeout_seconds": 600, **model_config.get("api_model", {})},
    }


def composition_config(args: argparse.Namespace, model_config: dict) -> dict:
    source_args = args.source or []
    if args.anchor:
        source_args = [args.anchor, *source_args]
    if not source_args:
        raise ValueError("Compose mode needs at least one --anchor or --source DIRECTORY COUNT")
    sources = []
    directories = set()
    for index, (directory_arg, count_arg) in enumerate(source_args):
        directory = Path(directory_arg).resolve()
        flag = "--anchor" if args.anchor and index == 0 else "--source"
        try:
            count = int(count_arg)
        except ValueError:
            count = 0
        if count < 1:
            raise ValueError(f"{flag} count must be a positive integer: {directory_arg} {count_arg}")
        if directory in directories:
            raise ValueError(f"Reference directory specified twice: {directory}")
        directories.add(directory)
        source = {"directory": str(directory), "count": count}
        if args.anchor:
            source["role"] = "anchor" if index == 0 else "accessory"
        sources.append(source)
    output_dir = (args.out or Path("compositions")).resolve()
    if any(output_dir == directory or output_dir / "images" == directory for directory in directories):
        raise ValueError("Choose an output directory separate from the reference directories")
    prompt = args.prompt.strip() if args.prompt is not None else DEFAULT_PROMPT
    if not prompt:
        raise ValueError("--prompt must contain text")
    counts = [source["count"] for source in sources]
    count = prod(counts) if args.anchor else max(counts)
    strategy = "cartesian" if args.anchor else "one-per-source"
    return {
        "dataset": {"n": count, "output_dir": str(output_dir), "seed": 17},
        "backend": "minimax",
        **composition_models(model_config),
        "composition": {
            "sources": sources, "prompt": prompt, "strategy": strategy, "prompt_version": 2,
            "piercing_side": args.piercing_side or "auto", "use_accessory_prompt": args.use_accessory_prompt,
        },
    }


def resolve_config_path(requested: Path | None, write_default: bool = False) -> Path:
    if requested is None:
        legacy = Path(FACE_CONFIG_NAME).with_suffix(".json")
        return legacy if legacy.is_file() else CONFIG_DIR / FACE_CONFIG_NAME
    if write_default or requested.is_file():
        return requested
    yaml_path = requested.with_suffix(".yaml") if requested.suffix in {"", ".json"} else requested
    if yaml_path.is_file():
        return yaml_path
    if requested.parent == Path(".") and (CONFIG_DIR / yaml_path.name).is_file():
        return CONFIG_DIR / yaml_path.name
    return requested


def main() -> None:
    args = parse_args()
    if args.checkpoint_every < 1:
        raise SystemExit("--checkpoint-every must be >=1")
    compose = args.mode == "compose"
    config_path = resolve_config_path(args.config, args.write_default_config)
    if args.write_default_config:
        if config_path.exists():
            raise SystemExit(f"Config already exists, refusing to overwrite: {config_path}")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        if config_path.suffix == ".json":
            write_json_atomic(config_path, DEFAULT_CONFIG)
        else:
            write_config(config_path, DEFAULT_CONFIG)
        print(f"Config written: {config_path.resolve()}")
        return
    compose_options = (args.anchor, args.source, args.prompt, args.repeats, args.piercing_side)
    if not compose and (any(value is not None for value in compose_options) or args.use_accessory_prompt):
        raise SystemExit("Composition options require --mode compose")
    cfg = {}
    if not compose or args.config is not None or args.override:
        if not config_path.is_file():
            raise SystemExit(f"Config not found: {config_path}. Run --write-default-config first.")
        try:
            cfg = load_config(config_path, args.override)
        except (OSError, TypeError, ValueError) as exc:
            raise SystemExit(str(exc)) from None
    if args.model_profile is not None:
        profile_path = args.model_profile
        if not profile_path.is_file() and profile_path.parent == Path("."):
            profile_path = MODEL_DIR / profile_path.with_suffix(".yaml").name
        try:
            profile = load_model_profile(profile_path)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from None
        if args.backend and args.backend != profile["backend"]:
            raise SystemExit("--backend conflicts with the model profile")
        args.backend = profile["backend"]
        for field in ("model", "api_model"):
            if field in profile:
                cfg[field] = {**cfg.get(field, {}), **profile[field]}
    if compose:
        try:
            cfg = composition_config(args, cfg)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        if args.repeats is not None and args.repeats != 1:
            cfg["composition"]["repeats"] = args.repeats
    if args.n is not None:
        cfg["dataset"]["n"] = args.n
    if args.out is not None and not compose:
        cfg["dataset"]["output_dir"] = str(args.out)
    if args.seed is not None:
        cfg["dataset"]["seed"] = args.seed
    if args.backend is not None and args.backend != cfg.get("backend", "flux"):
        cfg["backend"] = args.backend
    accessory = cfg.get("accessory")
    if args.mode is not None and not compose:
        if accessory is None:
            raise SystemExit("--mode requires an accessory config")
        accessory["mode"] = args.mode
    if accessory is not None:
        cfg["model"] = {**DEFAULT_CONFIG["model"], **cfg.get("model", {})}
    if cfg.get("backend", "flux") == "minimax":
        cfg["api_model"] = {**DEFAULT_CONFIG["api_model"], **cfg.get("api_model", {})}
        if args.steps is not None:
            raise SystemExit("--steps is only used by the flux backend")
    if args.steps is not None:
        cfg["model"]["steps"] = args.steps
    try:
        validate_config(cfg)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    output_dir = Path(cfg["dataset"]["output_dir"])
    expected_images = cfg["dataset"]["n"]
    if compose:
        expected_images *= cfg["composition"].get("repeats", 1)
    if accessory is not None:
        mode = accessory["mode"]
        expected_images *= len(accessory["modes"][mode])
        if args.out is None:
            output_dir /= mode
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = output_dir / "plan.jsonl"
    snapshot_path = output_dir / "run_config.json"
    if plan_path.exists() != snapshot_path.exists():
        raise SystemExit("Output directory has a partial plan/config; choose a clean directory or recover both files")
    if plan_path.exists():
        with snapshot_path.open("r", encoding="utf-8") as f:
            previous_cfg = json.load(f)
        if ({**previous_cfg, "postprocess": postprocess_options(previous_cfg)}
                != {**cfg, "postprocess": postprocess_options(cfg)}):
            raise SystemExit("Config changed since plan creation. Use another --out directory to prevent mixing datasets.")
        recs = read_jsonl(plan_path)
        if len(recs) != expected_images:
            raise SystemExit("Existing plan length does not match configuration")
        print(f"Resuming existing immutable plan: {plan_path}")
    else:
        try:
            if compose:
                recs = make_composition_plan(cfg)
            elif accessory is not None:
                recs = make_accessory_plan(cfg)
            else:
                recs = make_plan(cfg)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        write_json_atomic(snapshot_path, cfg)
        write_jsonl_atomic(plan_path, recs)
        print(f"Created plan: {plan_path}")
    write_manifest(output_dir, recs)
    report(output_dir, recs, cfg)
    if args.dry_run:
        if accessory is None and not compose:
            report_ethnicities(recs, cfg)
        print("Dry run: no model was loaded; no pictures were generated.")
        return
    generate(cfg, output_dir, recs, checkpoint_every=args.checkpoint_every, env_file=args.env_file)


if __name__ == "__main__":
    main()
