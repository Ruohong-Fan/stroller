"""Cabin bodies for the first assembled previews of the stroller catalogue."""

from __future__ import annotations

from functools import lru_cache
import math
import struct

from catalog_modeling import group, rim_tube, shell_loft
from create_d02_double_seat import Geometry, MATERIALS, ROOT, compose_rotations, cross
from generate_wheel_variants import read_glb, read_positions


def canopy(groups, sections, fabric="canopy"):
    """Sew a continuous hood between shaped transverse bows."""
    rows = [
        [(x, y + arch * math.sin(t * math.pi / 16), -half_width * math.cos(t * math.pi / 16))
         for t in range(17)]
        for x, y, half_width, arch in sections
    ]
    for front, rear in zip(rows, rows[1:]):
        for i in range(len(front) - 1):
            groups[fabric].quad(front[i], front[i + 1], rear[i + 1], rear[i])
    for row in rows:
        groups["canopy_rib"].tube(row, 0.0045, (1, 0, 0), sides=8)
    for start in (0, -1):
        groups["canopy_rib"].tube([row[start] for row in rows], 0.004, (0, 0, 1), sides=8)


def rounded_pad(geometry, x, y, length, width, *, depth=0.033, radius=0.043,
                front_width=None, pitch=0):
    before = len(geometry.vertices)
    geometry.seat_pad((x, y, 0), (length, depth, width), radius, 0.007, 0.004,
                      front_width=front_width)
    if pitch:
        c, s = math.cos(pitch), math.sin(pitch)
        geometry.vertices[before:] = [
            (x + (a-x)*c - (b-y)*s, y + (a-x)*s + (b-y)*c, z)
            for a, b, z in geometry.vertices[before:]
        ]
        geometry.normals[before:] = [(a*c-b*s, a*s+b*c, z) for a, b, z in geometry.normals[before:]]


MATERIALS["pet_screen"] = ([0.10, 0.22, 0.19, 0.48], 0, 0.94)
MATERIALS["pet_zip_tape"] = ([0.080, 0.142, 0.128, 1], 0, 0.72)
MATERIALS["pet_zip"] = ([0.46, 0.53, 0.44, 1], 0.25, 0.63)

PET_DOOR_ARCH = .44
PET_DOOR_RISE = .140
PET_SHADE_BOW = .68
PET_CROSS_SEGMENTS = 16


def small_pet_sill(x, y, z):
    """Dip the entry lip at the nose and leave the shell by the docks untouched."""
    t = min(1, max(0, (-.138-x)/.058))
    return x, y - .036*t*t*(3-2*t), z


class SmallPetCanopy:
    def __init__(self, rim):
        border = {(round(x, 9), y, round(abs(z), 9)) for x, y, z in rim}
        self.sides = sorted(border)
        self.front = self.sides[0][0] + .002
        self.rear = self.sides[-1][0] - .002
        self.slices = sorted({PET_DOOR_ARCH, PET_SHADE_BOW, *(i/16 for i in range(17)),
                              *((x-self.front)/(self.rear-self.front)
                                for x, _, _ in self.sides if self.front < x < self.rear)})
        front_slices = [t for t in self.slices if t <= PET_DOOR_ARCH]
        self.closed = [(t/PET_DOOR_ARCH, self.door_row(t)) for t in front_slices]

    def section(self, t):
        x = self.front + (self.rear-self.front)*t
        (a, ay, az), (b, by, bz) = next((p, q) for p, q in zip(self.sides, self.sides[1:])
                                      if p[0] <= x <= q[0] and p[0] < q[0])
        ratio = (x-a)/(b-a)
        return x, ay+(by-ay)*ratio-.001, az+(bz-az)*ratio-.002

    def point(self, t, step, rise):
        x, y, half = self.section(t)
        angle = math.pi*step/PET_CROSS_SEGMENTS
        bow = math.sin(angle) if 0 < step < PET_CROSS_SEGMENTS else 0
        return x, y+rise*bow, -half*math.cos(angle)

    def door_row(self, t):
        rise = PET_DOOR_RISE * math.sin(math.pi/2*t/PET_DOOR_ARCH)**.80
        return [self.point(t, step, rise) for step in range(PET_CROSS_SEGMENTS+1)]

    def roof(self, spread, shade):
        def row(reference):
            points = []
            for step in range(PET_CROSS_SEGMENTS+1):
                t = reference
                if 0 < step < PET_CROSS_SEGMENTS and PET_DOOR_ARCH < reference < 1:
                    bow = math.sin(math.pi*step/PET_CROSS_SEGMENTS)
                    seam = PET_SHADE_BOW + (shade-PET_SHADE_BOW)*bow
                    if reference <= PET_SHADE_BOW:
                        t = PET_DOOR_ARCH + (seam-PET_DOOR_ARCH)*(reference-PET_DOOR_ARCH)/(PET_SHADE_BOW-PET_DOOR_ARCH)
                    else:
                        t = seam + (1-seam)*(reference-PET_SHADE_BOW)/(1-PET_SHADE_BOW)
                aft = (t-PET_DOOR_ARCH)/(1-PET_DOOR_ARCH)
                rise = PET_DOOR_RISE*math.cos(math.pi/2*aft)**.72 + spread*math.sin(math.pi*aft)
                points.append(self.point(t, step, rise))
            return points

        roof = group("pet_screen", "pet_fabric", "canopy_rib")
        aft_slices = [t for t in self.slices if t >= PET_DOOR_ARCH]
        rows = [row(reference) for reference in aft_slices]
        for reference, fore, aft in zip(aft_slices, rows, rows[1:]):
            name = "pet_screen" if reference < PET_SHADE_BOW else "pet_fabric"
            pet_panel_strip(roof[name], fore, aft)
        roof["canopy_rib"].tube(row(PET_SHADE_BOW), .0032, (1, 0, 0), sides=8)
        roof["canopy_rib"].tube(row(.84), .0026, (1, 0, 0), sides=8)
        return roof

    def door(self, progress):
        """Take up the unzipped panel into a low roll in front of its sewn hem."""
        rows = []
        front = self.closed[0][1]
        for distance, closed in self.closed:
            angle = 2*math.pi*distance
            forward = .009*(1-math.cos(angle)) + .008*distance
            lift = .008*math.sin(angle) + .007*distance
            swing = .014*math.sin(math.pi*progress)*distance
            row = []
            for (x, y, z), (nose, hem, hinge_z) in zip(closed, front):
                parked_z = hinge_z*(1-.08*distance)
                row.append((x*(1-progress)+(nose-forward)*progress-swing,
                            y*(1-progress)+(hem+lift)*progress,
                            z*(1-progress)+parked_z*progress))
            rows.append(row)

        pet_door = group("pet_screen", "pet_zip_tape", "pet_zip")
        for strip, (fore, aft) in enumerate(zip(rows, rows[1:])):
            for i in range(PET_CROSS_SEGMENTS):
                is_edge = strip == len(rows)-2 or i in (0, PET_CROSS_SEGMENTS-1)
                material = "pet_zip_tape" if is_edge else "pet_screen"
                pet_door[material].quad(fore[i], fore[i+1], aft[i+1], aft[i])
        # Paired zipper sliders move with the front flap.
        for side in (-1, 1):
            x, y, z = rows[-1][PET_CROSS_SEGMENTS//2 + side]
            pet_door["pet_zip"].box((x-.003, y+.003, z), (.008, .004, .011))
        return pet_door


def pet_panel_strip(geometry, fore, aft):
    for i in range(len(fore)-1):
        geometry.quad(fore[i], fore[i+1], aft[i+1], aft[i])


def pet_zip_outline(geometry, rows, radius):
    path = [*(row[0] for row in rows[:-1]), *rows[-1], *(row[-1] for row in reversed(rows[:-1]))]
    geometry.tube(path, radius, (0, 1, 0), sides=6)


def small_pet_canopy(parts, rim, motion):
    canopy_shape = SmallPetCanopy(rim)
    parts["pet_zip_tape"] = Geometry()
    pet_zip_outline(parts["pet_zip_tape"], [row for _, row in canopy_shape.closed], .0036)
    frames = tuple(canopy_shape.roof(spread, shade)
                   for spread, shade in ((-.019, .93), (0, .77), (.012, .51)))
    if motion is not None:
        motion["roof_frames"] = frames
        motion["door_frames"] = tuple(canopy_shape.door(phase/4) for phase in range(5))
        return
    for shape in (frames[-1], canopy_shape.door(0)):
        for material, geometry in shape.items():
            target = parts.setdefault(material, Geometry())
            target.vertices.extend(geometry.vertices)
            target.normals.extend(geometry.normals)


def pet_cabin(cabin_id, low, *, motion=None):
    length, width, center, rim_height, top = {
        "S02": (0.362, 0.304, -0.025, 0.155, 0.315),
        "S03": (0.620, 0.441, -0.055, 0.181, 0.388),
        "S04": (0.706, 0.543, -0.060, 0.199, 0.422),
    }[cabin_id]
    parts = group("pet_fabric", "pet_mesh", "upholstery", "canopy_rib", "guard_release")
    height = rim_height + 0.028 if low else rim_height
    # The slim side-mounted pod tucks over the receiver with a shallower sill.
    floor, shoulder, pad = (0.058, 0.078, 0.077) if cabin_id == "S02" else (0.045, 0.070, 0.070)
    rim = shell_loft(parts["pet_fabric"], [
        (center, floor, 0, length - 0.061, width - 0.042, 0.050),
        (center, shoulder, 0, length - 0.026, width - 0.026, 0.065),
        (center, height, 0, length, width, 0.075),
    ], inner=parts["upholstery"], rim_shape=small_pet_sill if cabin_id == "S02" else None)
    rim_tube(parts["pet_mesh"], rim, 0.005)
    rounded_pad(parts["upholstery"], center, pad, length - 0.079, width - 0.059, depth=0.023)
    if cabin_id == "S02":
        small_pet_canopy(parts, rim, motion)
        return parts
    if low:
        return parts

    cover = parts if motion is None else group("pet_fabric", "canopy_rib", "pet_mesh", "guard_release")
    fore, aft = center - length / 2 + 0.056, center + length / 2 - 0.055
    half = width * 0.491
    canopy(cover, [
        (fore, height + 0.051, half * .89, (top-height)*.48),
        (fore + length * .21, height + 0.077, half * .87, top-height-.077),
        (aft, height + .049, half * .84, (top-height)*.48),
    ], fabric="pet_fabric")
    mesh = cover["pet_mesh"]
    for side in (-1, 1):
        for i in range(12):
            x = fore + (aft - fore) * i / 11
            mesh.beam((x, height, side * half), (x, height + .054, side * half * .867), .0017, sides=5)
        for i in range(1, 5):
            t = i / 5
            mesh.beam((fore, height+.053*t, side*half*(1-.112*t)),
                      (aft, height+.049*t, side*half*(1-.147*t)), .0017, sides=5)
        mesh.beam((fore, height, side * half), (fore, height+.055, side*half*.89), .005)
        mesh.beam((aft, height, side * half), (aft, height+.050, side*half*.84), .005)
        cover["guard_release"].beam((fore + .025, height + .047, side * half * .9),
                                    (fore + .025, height + .035, side * half * .93), .003, sides=6)
    for i in range(12):
        t = -0.87 + 1.74 * i / 11
        mesh.beam((fore - 0.022, height, t * half), (fore, height+.052, t*half*.89), .0017, sides=5)
    if motion is not None:
        motion["cover"] = (cover, aft, height)
    return parts


def bassinet(low, *, motion=None):
    parts = group("bassinet_fabric", "liner", "canopy", "canopy_rib", "shell", "guardrail")
    x = -0.027
    rim = shell_loft(parts["bassinet_fabric"], [
        (x, .045, 0, .608, .329, .109),
        (x, .081, 0, .682, .369, .126),
        (x, .210, 0, .715, .394, .146),
    ], thickness=.013, inner=parts["liner"])
    rim_tube(parts["canopy_rib"], rim, .005)
    rounded_pad(parts["liner"], x, .086, .608, .327, radius=.096)
    if low:
        roof = [(.178, .211, .177, .043), (.232, .211, .168, .057), (.299, .207, .124, .024)]
    else:
        roof = [(.032, .213, .193, .192), (.142, .211, .190, .222),
                (.244, .212, .171, .177), (.305, .208, .109, .088), (.323, .194, .032, .025)]
    hood = parts if motion is None else group("canopy", "canopy_rib")
    canopy(hood, roof)
    if motion is not None:
        motion["canopy"] = (hood, roof[-1][0], roof[-1][1])
    for side in (-1, 1):
        parts["guardrail"].beam((-.128, .164, side * .192), (-.028, .166, side * .194), .008)
    return parts


def infant_carrier(low, *, motion=None):
    parts = group("carrier_shell", "upholstery", "liner", "guardrail", "guard_dock",
                  "guard_release", "harness", "canopy", "canopy_rib")
    rim = shell_loft(parts["carrier_shell"], [
        (.004, .033, 0, .410, .268, .085),
        (-.004, .087, 0, .514, .322, .128),
        (-.011, .187, 0, .540, .354, .132),
    ], thickness=.014, inner=parts["upholstery"])
    rim_tube(parts["guard_dock"], rim, .006)
    rounded_pad(parts["liner"], -.056, .108, .352, .265, depth=.028, radius=.048, pitch=.14)
    rounded_pad(parts["upholstery"], .100, .200, .228, .267, depth=.058, radius=.053, pitch=.66)
    rounded_pad(parts["liner"], .165, .253, .119, .214, depth=.052, pitch=.62)
    for side in (-1, 1):
        parts["harness"].tube([(.170, .280, side*.065), (.097, .209, side*.076),
                               (-.048, .138, side*.019)], .008, (0, 1, 0), sides=8)
        parts["guard_dock"].beam((-.012, .180, side * .169), (-.012, .180, side * .183), .026)
        parts["guard_release"].beam((-.012, .180, side * .185), (-.012, .180, side * .191), .013)
    parts["harness"].box((-.049, .145, 0), (.035, .021, .040))
    handle = [(0 if low else -.012, .180, -.184),
              (.121 if low else -.014, .228 if low else .345, -.176),
              (.234 if low else -.021, .232 if low else .435, -.141),
              (.247 if low else -.026, .240 if low else .467, -.064)]
    handle += [(a, b, -c) for a, b, c in reversed(handle)]
    grip = parts if motion is None else group("guardrail", "guard_dock")
    grip["guardrail"].tube(handle, .010, (1, 0, 0), sides=10)
    grip["guard_dock"].beam(handle[3], handle[4], .014, sides=10)
    hood = parts if motion is None else group("canopy", "canopy_rib")
    canopy(hood, [(.086 if low else .033, .195, .153, .105 if low else .144),
                   (.171, .206, .146, .116 if low else .165),
                   (.241, .203, .114, .077), (.254, .186, .061, .034)])
    if motion is not None:
        motion["handle"] = (grip, handle[0][0], handle[0][1])
        motion["canopy"] = (hood, .254, .186)
    return parts


def cargo_cabin(cabin_id, paired=False):
    length, width, center, bottom, top = {
        "S13": (.600, .450, -.050, .043, .222),
        "S14": (.670, .546, -.065, .040, .238),
        "S15": (.318, .278, -.020, -.069, .086),
    }[cabin_id]
    soft = cabin_id == "S15"
    if soft and paired:
        width = 0.232
    parts = group("cargo_fabric", "cargo_edge", "shell", "harness", "guard_release")
    lip = shell_loft(parts["cargo_fabric"], [
        (center, bottom, 0, length - (.082 if soft else .055), width - .053, .041),
        (center, bottom+.024, 0, length - .032, width - .028, .046),
        (center, top, 0, length, width, .054),
    ], thickness=.008, inner=parts["cargo_edge"])
    rim_tube(parts["cargo_edge"], lip, .005 if soft else .009)
    for side in (-1, 1):
        for x in (center-length*.27, center+length*.27):
            geometry = parts["harness" if soft else "cargo_edge"]
            geometry.tube([(x, bottom+.012, side*(width/2-.024)),
                           (x, bottom+.048, side*(width/2-.011)),
                           (x, top+.002, side*(width/2-.003))],
                          .006 if soft else .007, (1, 0, 0), sides=8)
        parts["shell"].beam((center-length*.24, bottom+.015, side*width*.32),
                            (center+length*.24, bottom+.015, side*width*.32), .008, sides=8)
        parts["guard_release"].box((center+.038, top+.002, side*(width/2-.011)), (.043, .010, .024))
    return parts


def rotate_vec(quaternion, vector):
    q = quaternion[:3]
    a = cross(q, vector)
    b = cross(q, a)
    return tuple(vector[i] + 2 * (quaternion[3]*a[i] + b[i]) for i in range(3))


def seat_keyframe(doc, binary, animation, time):
    """Read an exact authored detent from D02's packed float animation tracks."""
    clip = next(clip for clip in doc["animations"] if clip["name"] == animation)

    def values(index):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        dimensions = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[accessor["type"]]
        return struct.unpack_from(f"<{accessor['count'] * dimensions}f", binary, offset)

    pose = {}
    for channel in clip["channels"]:
        sampler = clip["samplers"][channel["sampler"]]
        keys = values(sampler["input"])
        samples = values(sampler["output"])
        size = len(samples) // len(keys)
        start = keys.index(time) * size
        target = channel["target"]
        pose.setdefault(target["node"], {})[target["path"]] = samples[start:start+size]
    return pose


@lru_cache(maxsize=3)
def child_seat(profile):
    """Bake the same D02 seat with an authored pose for the catalogue layout."""
    source = ROOT / "models/double_cabin/D02_w550_state1_wheel_M.glb"
    doc, binary = read_glb(source)
    nodes = doc["nodes"]
    root = next(i for i, node in enumerate(nodes) if node.get("name") == "D02_Front_Shell")
    pose = {}
    if profile == "sitting":
        pose = seat_keyframe(doc, binary, "D02_Front_canopy", 0.25)
    elif profile == "tucked":
        pose = seat_keyframe(doc, binary, "D02_Front_legrest", 1.0)
    parts = {}

    def add(index, parent_pos, parent_quat):
        node = nodes[index]
        override = pose.get(index, {})
        offset = rotate_vec(parent_quat, node.get("translation", (0, 0, 0)))
        position = tuple(a + b for a, b in zip(parent_pos, offset))
        local_rotation = override.get("rotation", node.get("rotation", (0, 0, 0, 1)))
        quaternion = compose_rotations(parent_quat, local_rotation)
        if "mesh" in node:
            for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                material = doc["materials"][primitive["material"]]["name"].removeprefix("D02_")
                if material not in parts:
                    parts.update(group(material))
                g = parts[material]
                attributes = primitive["attributes"]
                points = read_positions(doc, binary, attributes["POSITION"])
                weights = override.get("weights", ())
                for weight, target in zip(weights, primitive.get("targets", ())):
                    if weight:
                        offsets = read_positions(doc, binary, target["POSITION"])
                        points = [tuple(a + weight*b for a, b in zip(p, delta)) for p, delta in zip(points, offsets)]
                points = [tuple(a + b for a, b in zip(rotate_vec(quaternion, p), position)) for p in points]
                if any(weights):
                    for a, b, c in zip(points[::3], points[1::3], points[2::3]):
                        g.triangle(a, b, c)
                else:
                    g.vertices.extend(points)
                    g.normals.extend(rotate_vec(quaternion, n) for n in read_positions(doc, binary, attributes["NORMAL"]))
        for child in node.get("children", ()):
            add(child, position, quaternion)

    add(root, (0, 0, 0), (0, 0, 0, 1))
    return parts


@lru_cache(maxsize=None)
def cabin_geometry(cabin_id, width, profile="standard"):
    low = profile == "low"
    if cabin_id in ("S01", "S08", "S09"):
        from single_cabin_catalog import special_cabin_geometry
        return special_cabin_geometry(cabin_id, width, profile)
    if cabin_id in ("S02", "S03", "S04"):
        return pet_cabin(cabin_id, low)
    if cabin_id == "S05":
        return child_seat(profile)
    if cabin_id == "S06":
        return bassinet(low)
    if cabin_id == "S07":
        return infant_carrier(low)
    if cabin_id in ("S10", "S11", "S12"):
        from multi_cabin_geometry import multi_cabin_geometry
        return multi_cabin_geometry(cabin_id, width, profile)
    if cabin_id in ("S13", "S14", "S15"):
        return cargo_cabin(cabin_id, paired=profile == "paired")
    raise ValueError(f"Unknown cabin {cabin_id}")
