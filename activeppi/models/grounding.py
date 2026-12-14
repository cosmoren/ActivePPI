"""Ground a language description in one RGB frame using the configured GB10 model."""
import io
import json

from PIL import Image


def encode_rgb(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


STATUS = ("visible", "partial", "ambiguous", "absent")
SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": list(STATUS)},
        "bbox": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                 "maxItems": 4},
        "evidence": {"type": "string"},
    },
    "required": ["status", "bbox", "evidence"],
    "additionalProperties": False,
}


def locate(client, image, target):
    prompt = (
        "Locate the object matching this description in this camera image: " + json.dumps(target) +
        ". Consider shape, parts and spatial relations. Color matters only if the description specifies it. "
        "If exactly one complete instance matches, use visible. If it is cut off or occluded, use partial. "
        "If multiple instances match without a distinguishing cue, use ambiguous. If none match, use absent. "
        "For visible or partial, return the tight visible bounding box as [left,top,right,bottom] normalized "
        "to 0..1000 along each image axis. For absent or ambiguous, return an empty bbox. Briefly describe "
        "the visible evidence. Only report what the pixels support."
    )
    with Image.open(io.BytesIO(image)) as picture:
        width, height = picture.size
    reply, _, elapsed = client.structured_vision(image, prompt, "target_grounding", SCHEMA)
    if not isinstance(reply, dict) or set(reply) != {"status", "bbox", "evidence"}:
        raise ValueError("Malformed grounding reply")
    status, box = reply["status"], reply["bbox"]
    if status not in STATUS or not isinstance(reply["evidence"], str) or not reply["evidence"].strip():
        raise ValueError("Invalid grounding status or evidence")
    result = {"status": status, "evidence": reply["evidence"], "latency_s": round(elapsed, 3)}
    if status in ("absent", "ambiguous"):
        if box != []:
            raise ValueError("Non-unique target with a proposed box")
        return result
    if (not isinstance(box, list) or len(box) != 4 or
            any(type(x) is not int or not 0 <= x <= 1000 for x in box)):
        raise ValueError("Invalid grounding box")
    x1, y1, x2, y2 = [round(v * n / 1000) for v, n in zip(box, (width, height, width, height))]
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Degenerate grounding box")
    result["bbox_xywh"] = [x1, y1, x2 - x1, y2 - y1]
    return result
