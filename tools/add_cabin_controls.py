#!/usr/bin/env python3
"""Author discrete mechanical component poses in the assembled cabin previews."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from catalog_cabin_geometry import (
    INFANT_RIM_CENTERS, PET_HANDLE_ANGLES, bassinet, infant_carrier, pet_cabin, rotate_vec, seat_keyframe,
)
from catalog_modeling import group
from create_d02_double_seat import (
    AXIS_X, AXIS_Y, AXIS_Z, Geometry, ROOT, clip, compose_rotations, make_seat, mesh_node, rotation, unit,
)
from generate_wheel_variants import read_glb, write_glb
from multi_cabin_geometry import multi_cabin_geometry
from pet_ramp import add_ramp
from single_cabin_catalog import adult_geometry, sling_geometry


LABELS = {
    "S01": "儿童轻便布兜", "S02": "小宠舱", "S03": "中宠舱", "S04": "大宠舱",
    "S05": "单儿童坐席", "S06": "婴儿睡篮", "S07": "婴儿提篮", "S08": "中型成人座舱",
    "S09": "大型成人座舱", "S10": "双胞胎并排坐席", "S11": "两座儿童露营舱",
    "S12": "四座儿童露营舱", "S13": "中型载货舱", "S14": "大型载货舱", "S15": "小型软载货舱",
}


def steps(count):
    return tuple(i / (count - 1) for i in range(count))


class Cabin:
    def __init__(self, doc, binary, root, key, label):
        self.doc, self.binary = doc, binary
        self.root = root
        self.name = doc["nodes"][root]["name"]
        self.entry = {"key": key, "label": label, "controls": []}

    def body(self, parts, *, indexed=False):
        node = mesh_node(self.doc, self.binary, self.name + "_Body", parts, indexed=indexed)
        self.doc["nodes"][self.root]["mesh"] = self.doc["nodes"].pop()["mesh"]
        assert node == len(self.doc["nodes"])

    def add_part(self, name, parts, **node_props):
        part = mesh_node(self.doc, self.binary, self.name + "_" + name, parts, **node_props)
        self.doc["nodes"][self.root].setdefault("children", []).append(part)
        return part

    def control(self, key, label, options, initial, tracks, *, transition_ms=None, frame_on_change=False):
        name = self.name + "_" + key
        clip(self.doc, self.binary, name, tracks)
        self.entry["controls"].append({
            "key": key, "label": label, "options": list(options), "initial": initial, "clip": name,
            **({"transitionMs": transition_ms} if transition_ms is not None else {}),
            **({"frameOnChange": True} if frame_on_change else {}),
        })

    def hinge(self, key, label, options, parts, pivot, angles, initial=0, *, target=None):
        attitudes = [rotation(AXIS_Z, angle) for angle in angles]
        if target is None:
            target = self.add_part(key, parts, origin=pivot, translation=pivot, rotation=attitudes[initial])
        self.control(key, label, options, initial, [(target, "rotation", steps(len(options)), attitudes)])

    def cloth(self, key, label, options, frames, initial, *, transition_ms=None, indexed=False):
        ordered = [i for i in range(len(frames)) if i != initial]
        node = self.add_part(key, frames[initial], morphs=[frames[i] for i in ordered], indexed=indexed)
        weights = [(float(i == target),) for i in range(len(frames)) for target in ordered]
        self.control(key, label, options, initial, [(node, "weights", steps(len(frames)), weights)],
                     transition_ms=transition_ms)

    def latch(self, key, label, options, part, *, initial=0, enabled=(True, False)):
        scales = [(1, 1, 1) if on else (0, 0, 0) for on in enabled]
        self.doc["nodes"][part]["scale"] = scales[initial]
        self.control(key, label, options, initial, [(part, "scale", steps(len(options)), scales, "STEP")])


def warp_groups(groups, transform, change_normal):
    shapes = {}
    for material, source in groups.items():
        shape = shapes[material] = Geometry()
        shape.vertices.extend(transform(*p) for p in source.vertices)
        shape.normals.extend(change_normal(p, n) for p, n in zip(source.vertices, source.normals))
    return shapes


def open_hood(cabin, key, label, parts, back, height, *, initial=2):
    def frame(sx, sy):
        return warp_groups(parts,
                           lambda x, y, z: (back + sx * (x - back), height + sy * (y-height), z),
                           lambda _, n: unit((n[0] / sx, n[1] / sy, n[2])))

    groups = [frame(x, y) for x, y in ((.13, .34), (.59, .74), (1, 1))]
    cabin.cloth(key, label, ("收起", "半开", "展开"), groups, initial)


def add_pet(cabin, cabin_id, profile):
    motion = {}
    body = pet_cabin(cabin_id, profile, motion=motion)
    cabin.body(body, indexed=True)
    if cabin_id == "S02":
        pivot, handle = motion["carry_handle"]
        attitudes = [rotation(AXIS_Z, degrees) for degrees in PET_HANDLE_ANGLES]
        node = cabin.add_part("CarryHandle", handle, origin=pivot, translation=pivot, rotation=attitudes[1])
        track = (node, "rotation", steps(len(attitudes)), attitudes)
        cabin.control("handle", "提手", ("向前放平", "直立", "向后放平"), 1, [track], transition_ms=440)
        for key, label, frames in zip(("door", "rearDoor"), ("前拉链门", "后拉链门"), motion["door_frames"]):
            cabin.cloth(key, label, ("关闭", "打开"), frames, 0, transition_ms=480)
        return
    add_ramp(cabin, motion["ramp"])
    cabin.cloth("cover", "平顶网布", ("卷起", "半开", "拉链闭合"), motion["pet_hood_frames"],
                initial=2, transition_ms=450, indexed=True)


def add_bassinet(cabin, low):
    motion = {}
    cabin.body(bassinet(low, motion=motion))
    open_hood(cabin, "canopy", "顶篷", *motion["canopy"], initial=0)


def add_carrier(cabin, low):
    motion = {}
    cabin.body(infant_carrier(low, motion=motion))
    open_hood(cabin, "canopy", "顶篷", *motion["canopy"], initial=0)
    grip, x, y = motion["handle"]
    if low:
        # Keep the short lower hoop clear of its own canopy in both detents.
        options, angles, initial = ("收拢", "抬起"), (24, 42), 0
    else:
        options, angles, initial = ("提携", "前翻", "收拢"), (0, 24, 56), 2
    cabin.hinge("handle", "提手", options, grip, (x, y, 0), angles, initial)


def add_sling(cabin):
    groups = sling_geometry()
    moving = {key: groups.pop(key) for key in ("upholstery", "canopy_stay", "harness")}
    cabin.body(groups)

    def settle(reach):
        # The fabric tapers below the upper anchor and retains its sewn attachment.
        def position(x, y, z):
            weight = math.sin(math.pi * min(1, max(0, (y - .070) / .34))) ** 2
            return (x + reach * weight, y - .32 * reach * weight, z)

        def normal(p, n):
            u = max(0, min(1, (p[1] - .070) / .34))
            d = reach * math.pi / .34 * math.sin(2 * math.pi * u)
            return unit((n[0], (n[1] - d*n[0]) / (1 - .32*d), n[2]))

        return warp_groups(moving, position, normal)

    cabin.cloth("recline", "布兜支撑", ("挺坐", "后倾"), [moving, settle(.024)], 0)


def add_adult(cabin, width):
    motion = {}
    cabin.body(adult_geometry(width, motion=motion))
    cabin.hinge("backrest", "靠背", ("坐姿", "后倾"), motion["backrest"], (.155, .200, 0), (0, -10))
    deck = next((i for i, node in enumerate(cabin.doc["nodes"])
                 if node.get("name") == cabin.name + "_Footrest"), None)
    if deck is not None:
        nodes = cabin.doc["nodes"]
        hinge = (-.033, .135, 0)
        original = nodes[deck]
        footprint = original.pop("mesh")
        # Keep the stationary docking node separate from the platform pivot.
        pivot_node = len(nodes)
        original["name"] += "_Station"
        original["children"] = [pivot_node]
        nodes.append({"name": cabin.name + "_FootrestPivot", "translation": hinge,
                      "children": [pivot_node + 1]})
        nodes.append({"name": cabin.name + "_FootrestPlate", "mesh": footprint,
                      "translation": tuple(-v for v in hinge)})
        cabin.hinge("footrest", "脚踏板", ("平放", "上翻"), None, None, (0, -45), target=pivot_node)


def add_shared_seats(cabin, cabin_id, width, profile):
    guards = []
    cabin.body(multi_cabin_geometry(cabin_id, width, profile, guards=guards))
    for idx, ((x, _, z), _, groups) in enumerate(guards):
        row = "前排" if x < 0 else "后排"
        side = "左侧" if z < 0 else "右侧"
        where = side if cabin_id == "S10" else row if cabin_id == "S11" else row + side
        key = f"rail{idx+1}"
        rail = cabin.add_part(key, groups)
        cabin.latch(key, where + "护栏", ("锁定", "取下"), rail)


def add_cargo(cabin, cabin_id, profile):
    short_clearance = cabin.name.split("_")[0] in ("D14", "D16", "D17", "D18", "D19")
    if cabin_id == "S15" or short_clearance:
        key = "strap"
        near, tight = group("harness"), group("harness")
        x, rim, width = {
            "S13": (-.200, .222, .450),
            "S14": (-.230, .238, .546),
            "S15": (-.020, .086, .232 if profile == "paired" else .278),
        }[cabin_id]
        near["harness"].box((x, rim-.003, width/2-.013), (.035, .006, .016))
        tight["harness"].box((x, rim+.005, 0), (.030, .006, width-.017))
        cabin.cloth(key, "货物束带", ("收在舱边", "跨舱固定"), [near, tight], 0)
        return
    key = "table"
    width, length, x, rim = {
        "S13": (.450, .600, -.050, .222),
        "S14": (.546, .670, -.065, .238),
    }[cabin_id]
    parts = group("cargo_edge", "shell")
    parts["cargo_edge"].seat_pad((0, 0, 0), (length-.011, .024, width-.008), .055, .007, .012)
    for side in (-1, 1):
        parts["shell"].box((.029, -.017, side*(width/2-.016)), (.079, .018, .018))
    table = cabin.add_part(key, parts, translation=(x, rim+.014, 0), extras={"foldOmit": True})
    cabin.latch(key, "桌板 " + ("A01" if cabin_id == "S13" else "A02"),
                ("取下", "安装"), table, enabled=(False, True))


SEAT_COMPONENTS = {
    "backrest": ("靠背", ("95°", "115°", "135°", "155°", "175°")),
    "canopy": ("顶篷", ("收起", "2 档", "3 档", "4 档", "5 档")),
    "legrest": ("腿托", ("微翘", "2 档", "3 档", "4 档", "收起")),
}


def author_seat_tracks(cabin, key, label, values, initial, poses, *, step=False):
    keys = set().union(*(pose.keys() for pose in poses))
    tracks = []
    for node in sorted(keys):
        defaults = cabin.doc["nodes"][node]
        paths = set().union(*(pose.get(node, {}).keys() for pose in poses))
        for path in sorted(paths):
            start = defaults.get(path, {"rotation": (0, 0, 0, 1), "translation": (0, 0, 0), "scale": (1, 1, 1)}.get(path))
            if path == "weights":
                fallback = poses[0][node][path]
                start = tuple(start) if start is not None else (0,) * len(fallback)
            targets = [pose.get(node, {}).get(path, start) for pose in poses]
            defaults[path] = targets[initial]
            samples = [(value,) for target in targets for value in target] if path == "weights" else targets
            tracks.append((node, path, steps(len(values)), samples, "STEP" if step else "LINEAR"))
    cabin.control(key, label, values, initial, tracks)


def add_child(cabin, profile, width, wheel):
    doc, binary, name = cabin.doc, cabin.binary, cabin.name
    previous = list(doc.get("animations", ()))
    make_seat(doc, binary, name, (0, 0), (0, 0), catalogue_root=cabin.root)
    # Keep the assembled geometry at its catalogue pose. Stacked child seats get
    # shorter upper/rear travel to protect the loading space between modules.
    paired = cabin.entry["key"] != "Cabin"
    limits = {"backrest": (0, 1, 2), "canopy": (0, 1, 2, 3, 4),
              "legrest": (0, 1, 4)} if paired else {}
    if width == 550 and name.split("_")[0] in ("D08", "D14", "D20"):
        limits["backrest"] = (0, 1)
    if name == "D17_Upper":
        limits["legrest"] = (0, 4)
    motions = []
    for key, (label, values) in SEAT_COMPONENTS.items():
        permitted = limits.get(key, tuple(range(5)))
        default = {"backrest": 0, "canopy": 1 if profile == "sitting" else 4,
                   "legrest": 4 if profile == "tucked" else 0}[key]
        motions.append((key, label, [values[i] for i in permitted], permitted.index(default),
                        [seat_keyframe(doc, binary, name+"_"+key, i/4) for i in permitted]))
    guards = [seat_keyframe(doc, binary, name+"_guard"+side, time)
              for side, time in (("Left", 0), ("Left", 1), ("Right", 1), ("Removed", 1))]
    if width == 650 and wheel == "S" and name in ("D05_Lower", "D06_Lower", "D23_Lower", "S05_Cabin"):
        # The wide receiver protrudes into the distal end's full swing on these installations.
        for opened, sign in zip(guards[1:3], (-1, 1)):
            hinge = next(iter(opened.values()))
            hinge["rotation"] = compose_rotations(rotation(AXIS_Y, sign * 26), rotation(AXIS_X, sign * 4.57))
    doc["animations"] = previous
    for args in motions:
        # These catalogue clips are selectors for model detents, not a continuous
        # animation through real space between locked states.
        author_seat_tracks(cabin, *args, step=True)
    author_seat_tracks(cabin, "guard", "前护栏", ("锁定", "左侧开启", "右侧开启", "取下"), 0, guards, step=True)


def articulate(doc, binary, width, wheel):
    scene = doc["scenes"][doc.get("scene", 0)]
    for root in scene["nodes"]:
        node = doc["nodes"][root]
        extra = node.get("extras", {})
        cabin_id = extra.get("cabinId")
        if not cabin_id:
            continue
        if cabin_id in INFANT_RIM_CENTERS:
            # Turn about the center of the rim so the basin keeps its place
            # between the handle and the neighboring module.
            level = node["rotation"]
            offset = rotate_vec(level, (2 * INFANT_RIM_CENTERS[cabin_id], 0., 0.))
            node["translation"] = [a + b for a, b in zip(node["translation"], offset)]
            node["rotation"] = compose_rotations(level, rotation(AXIS_Y, 180))
        role = node["name"].split("_")[-1]
        label = {"Lower": "下舱 · ", "Upper": "上舱 · "}.get(role, "") + LABELS[cabin_id]
        cabin = Cabin(doc, binary, root, role, label)
        profile = extra.get("profile", "standard")
        low = profile == "low"
        if cabin_id == "S01":
            add_sling(cabin)
        elif cabin_id in ("S02", "S03", "S04"):
            add_pet(cabin, cabin_id, profile)
        elif cabin_id == "S05":
            add_child(cabin, profile, width, wheel)
        elif cabin_id == "S06":
            add_bassinet(cabin, low)
        elif cabin_id == "S07":
            add_carrier(cabin, low)
        elif cabin_id in ("S08", "S09"):
            add_adult(cabin, width)
        elif cabin_id in ("S10", "S11", "S12"):
            add_shared_seats(cabin, cabin_id, width, profile)
        else:
            add_cargo(cabin, cabin_id, profile)
        scene.setdefault("extras", {}).setdefault("cabinControls", []).append(cabin.entry)
    return scene.get("extras", {}).get("cabinControls", [])


def compact_binary(doc, binary):
    """Discard replaced body geometry and source animation tracks while preserving the scene tree."""
    used_meshes = sorted({node["mesh"] for node in doc["nodes"] if "mesh" in node})
    mesh_indices = {old: new for new, old in enumerate(used_meshes)}
    meshes = [doc["meshes"][i] for i in used_meshes]
    for node in doc["nodes"]:
        if "mesh" in node:
            node["mesh"] = mesh_indices[node["mesh"]]

    references = []
    for mesh in meshes:
        for primitive in mesh["primitives"]:
            if "indices" in primitive:
                references.append((primitive, "indices"))
            for attributes in (primitive["attributes"], *primitive.get("targets", ())):
                references.extend((attributes, key) for key in attributes)
    for animation in doc["animations"]:
        for sampler in animation["samplers"]:
            references.extend((sampler, key) for key in ("input", "output"))

    offsets, compact_accessors = {}, []
    views, compact_views, payload = {}, [], bytearray()
    for ref, key in references:
        index = ref[key]
        if index not in offsets:
            accessor = doc["accessors"][index]
            view_index = accessor["bufferView"]
            if view_index not in views:
                view = doc["bufferViews"][view_index]
                start = view.get("byteOffset", 0)
                payload.extend(b"\0" * (-len(payload) % 4))
                compact_views.append({**view, "byteOffset": len(payload)})
                payload.extend(binary[start:start+view["byteLength"]])
                views[view_index] = len(compact_views) - 1
            compact_accessors.append({**accessor, "bufferView": views[view_index]})
            offsets[index] = len(compact_accessors) - 1
        ref[key] = offsets[index]
    doc.update(meshes=meshes, accessors=compact_accessors, bufferViews=compact_views,
               buffers=[{"byteLength": len(payload)}])
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--cabin", action="append")
    args = parser.parse_args()
    count = 0
    for mode in ("single", "double"):
        for path in sorted((args.models / (mode + "_cabin")).glob("*_state1_wheel_*.glb")):
            cabin_id, width, _, _, wheel = path.stem.split("_")
            if cabin_id == "D02" or args.cabin and cabin_id not in args.cabin:
                continue
            doc, binary = read_glb(path)
            scene = doc["scenes"][doc.get("scene", 0)]
            if scene.get("extras", {}).get("cabinControls"):
                continue
            entries = articulate(doc, binary, int(width[1:]), wheel)
            if len(entries) != (2 if mode == "double" else 1):
                raise ValueError(f"Unexpected cabin controls in {path.name}: {entries!r}")
            write_glb(path, doc, compact_binary(doc, binary))
            count += 1
    print(f"Added cabin controls to {count} models")


if __name__ == "__main__":
    main()
