"""Build compose prompts using only reference files and structured CSV data."""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from piercing_placement import PLACEMENT_RULES

DEFAULT_PROMPT = (
    "Create a single studio portrait with one main subject — a person. Keep the original face scale, "
    "identity, facial features, skin tone, hairstyle, body proportions, clothing, and portrait composition. "
    "Preserve the person's existing accessories except where a requested edit replaces one. "
    "Keep a clean white studio background, soft even lighting, and no text or decorative elements."
)
ACCESSORY_TRANSFER_PROMPT = (
    "Create a single photorealistic selfie-style portrait. Transfer the selected accessory or accessories onto the "
    "target person in Image A while preserving the target person's identity, face, hairstyle, skin tone, expression, "
    "pose, clothing, lighting, background, and selfie framing. Keep the result natural and photorealistic, with no "
    "text or decorative elements."
)
FACE_TRANSFER_PROMPT = (
    "Create a single photorealistic selfie-style portrait. Replace the face of the person in Image A with the face "
    "from Image B while preserving the target person's pose, hairstyle, body, clothing, lighting, background, and "
    "selfie framing. Match the target skin tone, lighting, and expression naturally. No text or decorative elements."
)
CAR_PORTRAIT_PROMPT = (
    "Create a single photorealistic selfie-style photo of the selected person sitting in a car behind the closed car "
    "window glass. Preserve the person's identity and facial features from the reference selfie. Show realistic glass "
    "reflections and the car interior, with the face clearly recognizable. No text or decorative elements."
)
TASK_PROMPTS = {
    "accessory_transfer": ACCESSORY_TRANSFER_PROMPT,
    "face_transfer": FACE_TRANSFER_PROMPT,
    "car_portrait": CAR_PORTRAIT_PROMPT,
}
PIERCING_SIDES = ("auto", "left", "right")
NUMBER_WORDS = {
    name: value for value, name in enumerate((
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
        "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    ))
}
COMPOUND_NUMBER = re.compile(r"([a-z]+)(?:[ -]([a-z]+))?")
TENS = {
    name: value * 10
    for value, name in enumerate(("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"), 2)
}
TIP_LABELS = {
    "none": "no separate exposed tips", "balls": "smooth ball ends", "cones": "short conical ends",
    "spikes": "pointed spike ends", "cubes": "small cube ends", "flat discs": "flat disc ends",
}
VISUAL_FIELDS = {
    "shape": "{value} shape", "material": "{value} material", "metal_color": "{value} color", "finish": "{value} finish",
    "thickness": "{value} gauge", "size": "{value} size", "tips": "{value}", "decoration": "{value} ornament",
    "decoration_color": "{value} decorative accent", "symmetry": "{value} jewelry design",
}
FACIAL_FEATURE_KINDS = {"skin_feature", "face_tattoo"}
SKIN_FEATURE_LABELS = {"scar": "healed scar", "mole": "mole", "birthmark": "birthmark"}
ACCESSORY_VIEW = re.compile(r"[_-](?:isolated|anatomical-crop|face-tattoo|front|angle[_-]?45|45deg|45)$", re.IGNORECASE)
VISUAL_SENTENCE = re.compile(
    r"(?:The piercing jewelry shape is [\w -]+|"
    r"It is [\w -]+ with [\w -]+ gauge, made of [\w -]+ in [\w -]+ color with a [\w -]+ finish|"
    r"It has [\w -]+, [\w -]+, and [\w -]+|The design is (?:symmetric|asymmetric))\.",
    re.IGNORECASE,
)
SCENE_WORDS = re.compile(
    r"\b(?:background|backdrop|studio|macro|crop\w*|composition|camera|lighting|framing|photograph\w*|"
    r"portrait|close[ -]?up|shot|view|angle|focus|pose|placement|anatom\w*|nose|nostril|eyebrow|earlobe|lip)\b",
    re.IGNORECASE,
)
PROMPT_SEPARATOR = re.compile(r"((?<=[.!?])[ \t]+|\r?\n+)")
PIERCING_REFERENCE_CLAUSE = re.compile(
    r"^(?:image\s+([a-z]+)\s+(?:is|shows)\s+.*\bpiercings?\b.*\breference\b|"
    r"(?:add|insert|place|put|transfer|apply|recreate|copy)\b.*\bpiercings?\b.*\bfrom\s+image\s+([a-z]+)\b|"
    r"use\s+image\s+([a-z]+)\s+.*\b(?:as|for)\s+.*\bpiercings?\b)",
    re.IGNORECASE,
)


def parse_quantity(value: str) -> int:
    value = value.strip().casefold()
    if re.fullmatch(r"[0-9]+", value):
        quantity = int(value)
    elif value in NUMBER_WORDS:
        quantity = NUMBER_WORDS[value]
    else:
        quantity = 0
        if match := COMPOUND_NUMBER.fullmatch(value):
            tens, units = match.groups()
            unit = NUMBER_WORDS.get(units, -1) if units else 0
            if tens in TENS and (1 <= unit <= 9 or units is None):
                quantity = TENS[tens] + unit
    if quantity < 1:
        raise ValueError(f"Invalid piercing quantity {value!r}. Expected a positive count such as 3 or 'three'.")
    return quantity


def metadata_path(directory: Path) -> Path:
    local = directory / "metadata.csv"
    parent = directory.parent / "metadata.csv"
    return parent if not local.is_file() and parent.is_file() else local


def kind_from_name(value: str) -> str:
    prefix = re.split(r"[_-]", value.casefold(), maxsplit=1)[0]
    if prefix == "piercing":
        return "piercing"
    if prefix in {"headwear", "hat", "cap", "beanie", "beret"}:
        return "headwear"
    return ""


@dataclass
class MetadataIndex:
    kind: str
    by_path: dict[str, dict[str, str]]
    by_file: dict[str, list[dict[str, str]]]
    by_item: dict[str, dict[str, str]]


class MetadataCatalog:
    def __init__(self) -> None:
        self.indexes: dict[Path, MetadataIndex] = {}

    def load(self, path: Path) -> MetadataIndex:
        if path not in self.indexes:
            data = MetadataIndex("", {}, {}, {})
            if path.is_file():
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    rows = csv.DictReader(handle)
                    fields = set(rows.fieldnames or ())
                    if "placement" in fields or {"quantity", "shape", "metal_color"} <= fields:
                        data.kind = "piercing"
                    elif {"model", "pattern", "fit"} <= fields:
                        data.kind = "headwear"
                    elif {"feature_type", "anatomical_region", "side"} <= fields:
                        data.kind = "skin_feature"
                    elif {"coverage_tier", "target_face_coverage_pct", "anatomical_region"} <= fields:
                        data.kind = "face_tattoo"
                    for row in rows:
                        values = {key: (value or "").strip() for key, value in row.items() if key is not None}
                        filename = PureWindowsPath(values.get("file_name", "")).name.casefold()
                        if filename:
                            relative = Path(values["file_name"].replace("\\", "/"))
                            resolved = str((path.parent / relative).resolve()).casefold()
                            data.by_path.setdefault(resolved, values)
                            data.by_file.setdefault(filename, []).append(values)
                        item = values.get("item_id", "").casefold()
                        if item:
                            data.by_item.setdefault(item, values)
            self.indexes[path] = data
        return self.indexes[path]

    def find(self, ref: dict) -> tuple[str, dict[str, str]]:
        files = [Path(frame["file_name"]) for frame in ref["frames"]]
        source = Path(ref["directory"])
        paths = list(dict.fromkeys([metadata_path(path.parent) for path in files] + [metadata_path(source)]))
        indexes = [self.load(path) for path in paths]
        matches = []
        for file in files:
            for path in dict.fromkeys((metadata_path(file.parent), metadata_path(source))):
                local = self.load(path)
                row = local.by_path.get(str(file).casefold())
                namesakes = local.by_file.get(file.name.casefold(), [])
                if row is None and len(namesakes) == 1:
                    row = namesakes[0]
                if row:
                    matches.append((local.kind, row))
                    break
        if len({row.get("item_id") for _, row in matches if row.get("item_id")}) > 1:
            raise ValueError("The reference images in one group describe different accessories.")
        if not matches:
            names = [ref["item_id"], *(file.stem for file in files)]
            candidates = [name.casefold() for name in names]
            candidates.extend(ACCESSORY_VIEW.sub("", name) for name in candidates[:])
            for index in indexes:
                row = next((index.by_item[key] for key in candidates if key in index.by_item), None)
                if row:
                    matches.append((index.kind, row))
                    break
        names = [ref["item_id"], source.name, *(file.stem for file in files)]
        if source.name.casefold() == "images":
            names.append(source.parent.name)
        name_kind = next((kind for name in names if (kind := kind_from_name(name))), "")
        if matches:
            kind, row = matches[0]
            declared_kind = row.get("reference_kind", "").casefold()
            if declared_kind in FACIAL_FEATURE_KINDS:
                return declared_kind, row
            return kind or kind_from_name(row.get("item_id", "")) or name_kind, row
        return next((index.kind for index in indexes if index.kind in {"headwear", "piercing"}), name_kind), {}


def image_name(index: int) -> str:
    label = ""
    while index:
        index, letter = divmod(index - 1, 26)
        label = chr(ord("A") + letter) + label
    return f"Image {label}"


def remove_mismatched_piercing_clauses(base: str, image_kinds: dict[str, str]) -> str:
    parts = PROMPT_SEPARATOR.split(base)
    kept = []
    for clause, separator in zip(parts[::2], [*parts[1::2], ""], strict=True):
        match = PIERCING_REFERENCE_CLAUSE.match(clause.lstrip())
        if match:
            letter = next(group for group in match.groups() if group)
            if image_kinds.get(f"Image {letter.upper()}") not in {"piercing", ""}:
                continue
        kept.append(clause + separator)
    return "".join(kept).strip()


def visual_description(row: dict[str, str]) -> str:
    attributes = []
    for field, template in VISUAL_FIELDS.items():
        value = row.get(field, "")
        if not value or (field == "decoration_color" and row.get("decoration") == "none"):
            continue
        if field == "tips":
            value = TIP_LABELS.get(value, value)
        phrase = "no added ornament" if field == "decoration" and value == "none" else template.format(value=value)
        attributes.append(phrase)
    if not attributes:
        return ""
    return "Preserve the jewelry's visual details, including " + ", ".join(attributes) + "."


def original_visual_notes(prompt: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", prompt.strip())
    return " ".join(
        sentence for sentence in sentences
        if VISUAL_SENTENCE.fullmatch(sentence) and not SCENE_WORDS.search(sentence)
    )


def anatomical_instruction(placement: str, quantity: int, side: str | None) -> str:
    rule = PLACEMENT_RULES[placement]
    region = rule["region"]
    if side:
        viewer = "left" if side == "right" else "right"
        region = f"the subject's {side.upper()} {region} (viewer’s {viewer.upper()})"
    else:
        region = f"the {region}"
    pieces = "piece" if quantity == 1 else "pieces"
    detail = rule["detail"]
    if placement != "septum":
        detail = f"within the {detail}"
    sentence = f"Place exactly {quantity} jewelry {pieces} from this reference only at {region}, {detail}."
    if quantity > 1:
        sentence += " Attach each piece to a distinct site within that region."
    return sentence


def quantity_constraints(placements: list[dict]) -> str:
    count = sum(item["quantity"] for item in placements)
    pieces = "piece" if count == 1 else "pieces"
    return (
        f"The entire final image must contain exactly {count} piercing jewelry {pieces} in total. "
        "Use only the specified sites and sides. Keep the opposite paired sites and all other areas free of piercing "
        "jewelry unless that site was explicitly specified. Remove extra or misplaced piercing jewelry. "
        "Do not duplicate, mirror, resize, or redesign the jewelry, or change the anatomy of the placement areas. "
        "Design symmetry describes the jewelry itself and never changes the placement or the number of pieces."
    )


def facial_feature_instruction(kind: str, images: str, row: dict[str, str], item_id: str) -> str:
    appearance = row.get("appearance_description", "")
    location = row.get("placement_description", "").rstrip(".")
    if not appearance or not location:
        raise ValueError(f"Reference {item_id!r} needs appearance_description and placement_description in metadata.csv.")

    if kind == "face_tattoo":
        feature = "facial tattoo design"
        detail = "Keep the ink on the skin and leave the eyes, lips, and inside of the nostrils clear."
    else:
        feature_type = row.get("feature_type", "").casefold()
        if feature_type not in SKIN_FEATURE_LABELS:
            raise ValueError(f"Unknown skin feature type {feature_type!r} for {item_id!r}.")
        feature = SKIN_FEATURE_LABELS[feature_type]
        detail = "Blend the feature naturally into the subject's skin with realistic texture and color."
        if feature_type == "scar" and not row.get("max_face_coverage_pct"):
            detail += " Limit the scar to 20% of the skin area of the full face."

    return (
        f"Use {images} only as the appearance reference for one {feature}. "
        f"Add it once to the main subject and confine it to the specified placement. The placement is {location}. "
        f"{appearance} {detail} Preserve the portrait's framing and the person's identity. "
        "Do not mirror or duplicate the feature or copy the reference person's face."
    )


def quoted_names(names: list[str]) -> str:
    quoted = [f'"{name}"' for name in names]
    if len(quoted) <= 1:
        return "".join(quoted)
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def task_prompt_parts(
    task: str, base: str, references: list[dict], accessory_names: list[str] | None = None,
) -> list[str]:
    if task not in TASK_PROMPTS:
        raise ValueError(f"Unknown task {task!r}.")
    names = [str(name).strip() for name in (accessory_names or []) if str(name).strip()]
    if task == "accessory_transfer" and not names:
        raise ValueError("Accessory transfer needs at least one accessory name.")
    name_text = quoted_names(names)
    single_accessory = len(names) == 1
    requested_items = "the requested accessory" if single_accessory else "the requested accessories"
    blocks = []
    roles: dict[str, list[str]] = {}
    next_index = 1
    for ref in references:
        labels = [image_name(index) for index in range(next_index, next_index + len(ref["frames"]))]
        next_index += len(labels)
        images = " and ".join(labels)
        role = ref.get("role") or ""
        roles.setdefault(role, []).extend(labels)
        if role == "anchor":
            if task == "accessory_transfer":
                blocks.append(
                    f"{labels[0]} is the target selfie. Preserve this person's identity, face, facial features, "
                    "hairstyle, skin tone, expression, head pose, body, clothing, lighting, background, and selfie "
                    f"framing. Transfer {requested_items} onto this person."
                )
            elif task == "face_transfer":
                blocks.append(
                    f"{labels[0]} is the target selfie. Preserve this person's head pose, gaze, expression, hairstyle, "
                    "body, clothing, lighting, background, and selfie framing; replace only the face."
                )
            elif task == "car_portrait":
                blocks.append(
                    f"{labels[0]} is the selected face reference. Preserve this person's identity and facial features."
                )
        elif role == "accessory_source":
            selected = "the accessory" if single_accessory else "the accessories"
            selected_these = "this accessory" if single_accessory else "these accessories"
            blocks.append(
                f"{images} is the source selfie of the person wearing {selected} to transfer: {name_text}. "
                f"Take only {selected_these} from {images}; ignore any other accessories worn by the source person. "
                "Do not copy the source person's face, identity, hair, body, clothing, pose, or background onto the "
                "target."
            )
        elif role == "face_source":
            blocks.append(
                f"{images} is the source face reference. Transfer the face and facial identity from {images} onto "
                "the person in Image A. Do not copy the source person's background, clothing, pose, or hairstyle."
            )
        else:
            blocks.append(f"{images} is a reference image for this {task.replace('_', ' ')} task.")
    if task == "accessory_transfer":
        target = roles.get("anchor", [""])[0]
        source = " and ".join(roles.get("accessory_source", [])) or "the source selfie"
        if not roles.get("anchor") or not roles.get("accessory_source"):
            raise ValueError("Accessory transfer needs a target photo and a source person photo.")
        selected = "the accessory" if single_accessory else "the accessories"
        pronoun = "it" if single_accessory else "them"
        appearance = "it appears" if single_accessory else "they appear"
        visibility = (
            "The requested accessory must be visible" if single_accessory
            else "All requested accessories must be visible"
        )
        blocks.append(
            f"Transfer {selected} named {name_text} from the source person in {source} onto the target person "
            f"in {target}, recreating {pronoun} directly as {appearance} in the source photo. Place each requested "
            "accessory exactly once in the matching natural position on the target person's body or face, with "
            "realistic scale, perspective, orientation, contact shadows, and occlusion by hair, ears, or clothing. "
            f"{visibility} on the target person. Preserve the target person's face, identity, skin tone, hairstyle, "
            "body, clothing, background, and selfie framing. Do not copy the source person's face, hairstyle, body, "
            "clothing, pose, or background, and do not add accessories other than the requested ones."
        )
    elif task == "face_transfer":
        target = roles.get("anchor", [""])[0]
        source = " and ".join(roles.get("face_source", [])) or "the source face reference"
        if not roles.get("anchor") or not roles.get("face_source"):
            raise ValueError("Face transfer needs a target photo and a source face photo.")
        blocks.append(
            f"Replace the face of the person in {target} with the face of the person in {source}. Preserve the target "
            "head pose, angle, gaze direction, expression, hairstyle, body, clothing, lighting, background, and selfie "
            "framing. Blend the transferred face naturally with matching skin tone, lighting, shadows, and realistic "
            "skin texture. Do not copy the source person's background, clothing, pose, or hairstyle, keep only one "
            "person, and do not add text."
        )
    elif task == "car_portrait":
        face = roles.get("anchor", [""])[0]
        if not roles.get("anchor"):
            raise ValueError("Car portrait needs a selected face photo.")
        blocks.append(
            f"Generate a new photorealistic selfie-style photo of the same person from {face} sitting inside a car, "
            "seen through the closed car window glass. Keep the person's face clearly visible and recognizable behind "
            "the glass. Show realistic glass reflections, subtle tint, glare, and transparency, with the car interior "
            "(seat, headrest, door frame, window) visible around the person. The person sits naturally in the car seat "
            "and looks toward the camera. Keep a single person, natural lighting, realistic skin and glass texture, "
            "and selfie-style framing. No text, watermark, or extra people."
        )
    if base.strip():
        blocks.insert(0, base.strip())
    return blocks


class ComposePrompt:
    def __init__(self, side: str = "auto", use_accessory_prompt: bool = False):
        if side not in PIERCING_SIDES:
            raise ValueError("The piercing side must be auto, left or right.")
        self.side = side
        self.use_accessory_prompt = use_accessory_prompt
        self.catalog = MetadataCatalog()

    def build(self, base: str, references: list[dict], seed: int) -> tuple[str, list[dict]]:
        paragraphs = []
        placements = []
        image_kinds: dict[str, str] = {}
        anchor_present = any(ref.get("role") == "anchor" for ref in references)
        side = random.Random(seed).choice(("left", "right")) if self.side == "auto" else self.side
        next_index = 1
        for ref in references:
            labels = [image_name(index) for index in range(next_index, next_index + len(ref["frames"]))]
            next_index += len(labels)
            first = labels[0]
            if ref.get("role") == "anchor":
                image_kinds.update(dict.fromkeys(labels, "anchor"))
                paragraphs.append(f"{first} is the main portrait. Use it as the sole person and preserve its framing.")
                if len(labels) == 2:
                    paragraphs.append(f"{labels[1]} is another view of the same person. Keep the framing from {first}.")
                continue
            kind, row = self.catalog.find(ref)
            image_kinds.update(dict.fromkeys(labels, kind))
            description = " and ".join(labels)
            if kind == "headwear":
                paragraphs.append(f"Put the headwear from {first} on the subject's head. Use the mannequin only as an accessory reference.")
            elif kind == "piercing":
                place = row.get("placement", "").casefold()
                if not row:
                    raise ValueError(f"Missing metadata.csv entry for piercing reference {ref['item_id']!r}.")
                if place not in PLACEMENT_RULES:
                    raise ValueError(f"Unknown piercing placement {place!r} for {ref['item_id']!r}.")
                try:
                    quantity = parse_quantity(row.get("quantity", ""))
                except ValueError as exc:
                    raise ValueError(f"{ref['item_id']}: {exc}") from None
                chosen = side if PLACEMENT_RULES[place]["sidedness"] == "single-sided" else None
                paragraphs.append(f"Use {description} only for jewelry appearance. Do not infer anatomical placement from the reference.")
                if visual := visual_description(row):
                    paragraphs.append(visual)
                if self.use_accessory_prompt and (notes := original_visual_notes(row.get("prompt", ""))):
                    paragraphs.append(notes)
                paragraphs.append(anatomical_instruction(place, quantity, chosen))
                placements.append({
                    "item_id": row.get("item_id") or ref["item_id"], "images": labels, "placement": place,
                    "quantity": quantity, "side": chosen, "viewer_side": {"left": "right", "right": "left"}.get(chosen),
                })
            elif kind in FACIAL_FEATURE_KINDS:
                paragraphs.append(facial_feature_instruction(kind, description, row, ref["item_id"]))
            else:
                purpose = "an accessory appearance reference for the main portrait" if anchor_present else "a visual reference"
                paragraphs.append(f"Use {description} as {purpose}.")
            if len(labels) == 2:
                paragraphs.append(f"{description} show two views of the same item. Use it once.")
        if placements:
            if any(item["placement"] == "ear" for item in placements):
                paragraphs.append("Keep the specified ear sufficiently visible to show the jewelry.")
            paragraphs.append(quantity_constraints(placements))
        if base := remove_mismatched_piercing_clauses(base, image_kinds):
            paragraphs.insert(0, base)
        return "\n\n".join(paragraphs), placements


class OptionPrompt(ComposePrompt):
    def __init__(
        self, task: str, side: str = "auto", use_accessory_prompt: bool = False,
        accessory_names: list[str] | None = None,
    ):
        super().__init__(side, use_accessory_prompt)
        if task not in TASK_PROMPTS:
            raise ValueError(f"Unknown task {task!r}.")
        self.task = task
        self.accessory_names = list(accessory_names or [])

    def build(self, base: str, references: list[dict], seed: int) -> tuple[str, list[dict]]:
        return "\n\n".join(task_prompt_parts(self.task, base, references, self.accessory_names)), []
