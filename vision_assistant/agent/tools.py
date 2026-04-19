"""Tool definitions and handlers for the Ollama vision agent."""

from __future__ import annotations
import json
import time
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from core.shared_state import SharedState
    from memory.object_history import ObjectHistory

# ------------------------------------------------------------------ #
#  Tool schema (Ollama / OpenAI function-calling format)              #
# ------------------------------------------------------------------ #

# Module-level YOLO model reference — set by streamlit_app.py after loading
_yolo_model = None

def set_yolo_model(model):
    global _yolo_model
    _yolo_model = model

# Semantic synonym map for find_object tool
_SYNONYMS: dict[str, list[str]] = {
    "clothes":     ["clothes", "coat rack", "wardrobe", "closet", "garments", "dress", "shirt", "hanging clothes", "clothing", "coat"],
    "coat rack":   ["coat rack", "wardrobe", "closet", "clothes", "clothing rack", "hanger", "coat"],
    "coat":        ["coat", "coat rack", "wardrobe", "clothes", "clothing", "garments"],
    "wardrobe":    ["wardrobe", "coat rack", "closet", "clothes", "cabinet", "coat"],
    "churidar":    ["churidar", "clothes", "coat rack", "wardrobe", "garments", "salwar", "dress", "clothing", "coat"],
    "salwar":      ["salwar", "churidar", "clothes", "coat rack", "wardrobe", "garments"],
    "phone":       ["phone", "mobile", "cell phone", "smartphone"],
    "mobile":      ["mobile", "phone", "cell phone", "smartphone"],
    "sofa":        ["sofa", "couch", "seat", "settee"],
    "couch":       ["couch", "sofa", "seat"],
    "tv":          ["tv", "television", "monitor", "screen", "display"],
    "television":  ["television", "tv", "monitor", "screen"],
    "laptop":      ["laptop", "computer", "notebook", "pc"],
    "bag":         ["bag", "backpack", "handbag", "purse", "suitcase"],
    "shoes":         ["shoes", "footwear", "sneakers", "sandals", "slippers"],
    "light switch":  ["light switch", "light switch.", "switch", "switchboard", "socket", "power outlet"],
    "switch":        ["switch", "light switch", "light switch.", "switchboard"],
    "switchboard":   ["switchboard", "light switch", "light switch.", "switch", "socket"],
}

def _get_synonyms(query: str) -> list[str]:
    q = query.lower().strip()
    for key, syns in _SYNONYMS.items():
        if q == key or q in syns:
            return list(dict.fromkeys([q] + syns))
    return [q]


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "update_detection_classes",
            "description": (
                "Updates the list of objects YOLO looks for. "
                "Call this whenever the user mentions a specific object they want to find or track. "
                "Always include common objects plus the new ones."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "classes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Full list of object names to detect, e.g. ['person','laptop','keychain','bed']",
                    }
                },
                "required": ["classes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_object",
            "description": (
                "Find a specific object in the current scene using semantic matching. "
                "Use this whenever the user asks 'where is X?' or 'can you see X?'. "
                "It automatically handles synonyms (e.g. 'coat rack' matches 'wardrobe')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The object to find, e.g. 'coat rack', 'clothes', 'churidar'",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_scene",
            "description": (
                "Returns all objects currently visible in the camera feed "
                "with labels, confidence scores, and how close they are "
                "(bbox_area_ratio near 1.0 = very close/large)."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_object_history",
            "description": (
                "Returns recently detected objects. Use for questions like "
                "'what did you see earlier?' or 'when did you last see a laptop?'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {
                        "type": "string",
                        "description": "Filter to a specific object type, e.g. 'laptop'. Omit for all.",
                    },
                    "since_seconds": {
                        "type": "number",
                        "description": "How far back to look in seconds. Default 300.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_proximity_alerts",
            "description": "Returns objects that are currently very close to the camera.",
            "parameters": {
                "type": "object",
                "properties": {
                    "threshold": {
                        "type": "number",
                        "description": "Minimum bbox_area_ratio to consider 'close'. Default 0.15.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_scene_summary",
            "description": (
                "Returns a structured summary: object counts, closest object, "
                "and any dangerous items present."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_dangerous_objects",
            "description": "Checks whether any dangerous objects (knife, car, etc.) are visible.",
            "parameters": {
                "type": "object",
                "properties": {
                    "custom_labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Extra labels to treat as dangerous.",
                    },
                },
                "required": [],
            },
        },
    },
]


# ------------------------------------------------------------------ #
#  Handlers                                                            #
# ------------------------------------------------------------------ #

def handle_find_object(args, state, history):
    query = args.get("query", "").strip()
    if not query:
        return json.dumps({"error": "No query provided."})

    synonyms = _get_synonyms(query)
    synonyms_lower = {s.lower() for s in synonyms}

    def _best_match(detections):
        matches = [d for d in detections if d.label.lower() in synonyms_lower]
        return max(matches, key=lambda d: d.confidence) if matches else None

    def _result(best):
        depth_map = state.get_depth_map()
        if depth_map is not None:
            try:
                dv = _get_depth_value(depth_map, best.bbox)
                proximity = _depth_label(dv)
                estimated_distance = _depth_meters(dv)
            except Exception:
                proximity = "very close" if best.bbox_area_ratio > 0.25 else "normal distance"
                estimated_distance = "unknown"
        else:
            proximity = "very close" if best.bbox_area_ratio > 0.25 else "normal distance"
            estimated_distance = "unknown"
        return json.dumps({
            "found": True, "query": query,
            "matched_as": best.label,
            "confidence": round(best.confidence, 2),
            "proximity": proximity,
            "estimated_distance": estimated_distance,
        })

    # 1. Always check existing detections first — depth values match what's shown in the table
    existing = state.get_current_detections()
    best = _best_match(existing)
    if best:
        return _result(best)

    # 2. Also try broader synonyms against existing detections before re-running YOLO
    broader = _get_synonyms(query) + list(synonyms_lower)
    broader_lower = {s.lower() for s in broader}
    broader_matches = [d for d in existing if d.label.lower() in broader_lower]
    if broader_matches:
        best = max(broader_matches, key=lambda d: d.confidence)
        return _result(best)

    # 2. Re-run YOLO with synonym classes and check again
    if _yolo_model is not None:
        frame = state.get_latest_frame()
        if frame is not None:
            from core.shared_state import Detection
            from config import DETECTION_CONFIDENCE
            _yolo_model.set_classes(synonyms)
            h, w = frame.shape[:2]
            area = max(h * w, 1)
            results = _yolo_model(frame, conf=DETECTION_CONFIDENCE, verbose=False)
            detections = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    label = r.names[int(box.cls)]
                    conf = float(box.conf)
                    ratio = ((x2 - x1) * (y2 - y1)) / area
                    detections.append(Detection(label, conf, (x1, y1, x2, y2), ratio))
            state.set_detections(frame, detections)
            history.record_all([d.label for d in detections])
            best = _best_match(detections)
            if best:
                return _result(best)
            all_visible = [d.label for d in detections]
        else:
            all_visible = [d.label for d in existing]
    else:
        all_visible = [d.label for d in existing]

    return json.dumps({
        "found": False, "query": query,
        "searched_synonyms": synonyms,
        "all_visible_objects": all_visible,
    })



def _get_depth_value(depth_map, bbox):
    import numpy as np
    x1, y1, x2, y2 = bbox
    h, w = depth_map.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    region = depth_map[y1:y2, x1:x2]
    return float(region.mean()) if region.size > 0 else 0.0


def _depth_label(metres: float) -> str:
    """Proximity label from real metric depth (ZoeDepth output in metres)."""
    if metres < 1.0:   return "Very Close"
    elif metres < 2.0: return "Close"
    elif metres < 4.0: return "Medium"
    else:              return "Far"


def _depth_meters(metres: float) -> str:
    """Format ZoeDepth metric value as a distance string."""
    if metres < 1000:
        return f"~{metres:.1f} m"
    return f"~{metres / 1000:.2f} km"


def handle_get_current_scene(args, state, history):
    detections = state.get_current_detections()
    if not detections:
        return json.dumps({"objects": [], "message": "No objects currently detected."})
    depth_map = state.get_depth_map()
    rows = []
    for d in detections:
        row = d.to_dict()
        if depth_map is not None:
            try:
                dv = _get_depth_value(depth_map, d.bbox)
                row["proximity"] = _depth_label(dv)
                row["estimated_distance"] = _depth_meters(dv)
            except Exception:
                pass
        rows.append(row)
    return json.dumps({"objects": rows, "count": len(rows)})


def handle_get_object_history(args, state, history):
    label = args.get("label")
    since = args.get("since_seconds", 300)
    entries = history.query(label=label, since_seconds=since, limit=25)
    if not entries:
        return json.dumps({"history": [], "message": "No objects found in that time window."})
    return json.dumps({"history": [e.to_dict() for e in entries]})


def handle_check_proximity_alerts(args, state, history):
    from config import PROXIMITY_THRESHOLD
    threshold = args.get("threshold", PROXIMITY_THRESHOLD)
    detections = state.get_current_detections()
    close = [d.to_dict() for d in detections if d.bbox_area_ratio >= threshold]
    return json.dumps({"close_objects": close, "threshold_used": threshold, "count": len(close)})


def handle_get_scene_summary(args, state, history):
    from config import PROXIMITY_THRESHOLD, DANGEROUS_LABELS
    detections = state.get_current_detections()
    counts: dict[str, int] = {}
    for d in detections:
        counts[d.label] = counts.get(d.label, 0) + 1
    closest = max(detections, key=lambda d: d.bbox_area_ratio) if detections else None
    dangerous = [d.label for d in detections if d.label.lower() in {dl.lower() for dl in DANGEROUS_LABELS}]
    return json.dumps({
        "total_objects": len(detections),
        "object_counts": counts,
        "closest_object": closest.to_dict() if closest else None,
        "dangerous_objects_present": dangerous,
        "timestamp": time.time(),
    })


def handle_check_dangerous_objects(args, state, history):
    from config import DANGEROUS_LABELS
    custom = set(args.get("custom_labels", []))
    all_dangerous = {d.lower() for d in DANGEROUS_LABELS} | {c.lower() for c in custom}
    detections = state.get_current_detections()
    found = [d.to_dict() for d in detections if d.label.lower() in all_dangerous]
    return json.dumps({"dangerous_objects": found, "count": len(found)})


def handle_update_detection_classes(args, state, history):
    classes = args.get("classes", [])
    if not classes:
        return json.dumps({"error": "No classes provided."})
    if _yolo_model is None:
        return json.dumps({"error": "YOLO model not available."})

    _yolo_model.set_classes(classes)

    # Re-run detection on the stored frame and return results immediately
    frame = state.get_latest_frame()
    if frame is not None:
        from core.shared_state import Detection
        from config import DETECTION_CONFIDENCE
        h, w = frame.shape[:2]
        area = max(h * w, 1)
        results = _yolo_model(frame, conf=DETECTION_CONFIDENCE, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                label = r.names[int(box.cls)]
                conf = float(box.conf)
                ratio = ((x2 - x1) * (y2 - y1)) / area
                detections.append(Detection(label, conf, (x1, y1, x2, y2), ratio))
        state.set_detections(frame, detections)
        history.record_all([d.label for d in detections])
        detected = [d.to_dict() for d in detections]
        if detected:
            return json.dumps({
                "updated": True, "classes": classes,
                "detected_objects": detected,
                "note": "These are the objects found after updating classes. Use these to answer the user — do NOT say 'not found' if a related object is visible."
            })
        return json.dumps({"updated": True, "classes": classes, "detected_objects": [], "note": "No objects detected with these classes."})

    return json.dumps({"updated": True, "classes": classes, "count": len(classes)})


HANDLERS = {
    "find_object": handle_find_object,
    "update_detection_classes": handle_update_detection_classes,
    "get_current_scene": handle_get_current_scene,
    "get_object_history": handle_get_object_history,
    "check_proximity_alerts": handle_check_proximity_alerts,
    "get_scene_summary": handle_get_scene_summary,
    "check_dangerous_objects": handle_check_dangerous_objects,
}


def dispatch(tool_name: str, args: dict, state, history) -> str:
    handler = HANDLERS.get(tool_name)
    if handler is None:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})
    return handler(args, state, history)
