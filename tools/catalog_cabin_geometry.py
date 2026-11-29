"""Cabin bodies for the first assembled previews of the stroller catalogue."""

from __future__ import annotations

from functools import lru_cache
import math
import struct

from catalog_modeling import group, joined_loops, rim_tube, rounded_loop, shell_loft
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


MATERIALS.update({
    "pet_screen": ([.15, .23, .21, .34], 0, .94),
    "pet_zip_tape": ([.086, .101, .095, 1], 0, .77),
    "pet_zip": ([.48, .51, .46, 1], .25, .63),
    "pet_pivot": ([.27, .31, .28, 1], .36, .57),
    "pet_crown": ([.067, .086, .077, 1], 0, .89),
    "pet_hood_rib": ([.125, .153, .136, 1], .14, .68),
})

PET_DOOR_RISE = .155
PET_CROSS_SEGMENTS = 12


class SmallPetCanopy:
    def __init__(self, rim):
        border = {(round(x, 9), y, round(abs(z), 9)) for x, y, z in rim}
        self.sides = sorted(border)
        self.front = self.sides[0][0] + .002
        self.rear = self.sides[-1][0] - .002
        middle_x, middle_y, half = self.section(.5)
        self.pivot = (middle_x, middle_y + .009, 0)
        self.arch = (.483, .517)
        self.shade_shoulder = .75
        self.shade_span = half + .004

    def section(self, t):
        x = self.front + (self.rear-self.front)*t
        (a, ay, az), (b, by, bz) = next((p, q) for p, q in zip(self.sides, self.sides[1:])
                                      if p[0] <= x <= q[0] and p[0] < q[0])
        ratio = (x-a)/(b-a)
        return x, ay+(by-ay)*ratio-.001, az+(bz-az)*ratio-.002

    def mesh_row(self, t):
        x, y, half = self.section(t)
        progress = min(1., t/self.arch[0])
        rise = PET_DOOR_RISE * (.78*progress + .22*math.sin(math.pi/2*progress))
        if t > self.arch[1]:
            # The rear shoulder follows the shade sweep, then slopes to the rim.
            shoulder_x = self.section(self.shade_shoulder)[0]
            offset = min(x, shoulder_x) - self.pivot[0]
            rise = math.sqrt(PET_DOOR_RISE**2 - offset**2) - .009*min(1., (t-self.arch[1])/.07)
            if t > self.shade_shoulder:
                rise *= (1-t) / (1-self.shade_shoulder)
        return [(x, y + rise * math.sin(math.pi*i/PET_CROSS_SEGMENTS),
                 -half * math.cos(math.pi*i/PET_CROSS_SEGMENTS))
                for i in range(PET_CROSS_SEGMENTS+1)]

    def entrance(self, rear):
        start, stop = (1., self.arch[1]) if rear else (0., self.arch[0])
        result = {start+(stop-start)*i/8 for i in range(9)}
        if rear:
            result.add(self.shade_shoulder)
        result.update((x-self.front)/(self.rear-self.front)
                      for x, _, _ in self.sides if min(start, stop) < (x-self.front)/(self.rear-self.front) < max(start, stop))
        return [((t-start)/(stop-start), self.mesh_row(t))
                for t in sorted(result, reverse=rear)]

    def fixed_mesh(self, parts):
        pet_panel_strip(parts["pet_crown"], *(self.mesh_row(t) for t in self.arch))
        parts["pet_hood_rib"].tube(self.mesh_row(.5), .0048, (1, 0, 0), sides=8)
        for rear in (False, True):
            pet_zip_outline(parts["pet_zip_tape"], [row for _, row in self.entrance(rear)], .0036)

        middle_x, middle_y, half = self.section(.5)
        for side in (-1, 1):
            # A pair of short coaxial hubs anchors the bows without a bar inside the pod.
            parts["pet_zip_tape"].box((middle_x, middle_y-.012, side*(half-.004)), (.038, .036, .012))
            parts["pet_pivot"].beam((middle_x, self.pivot[1], side*(half-.007)),
                                    (middle_x, self.pivot[1], side*(half+.012)), .011, sides=10)
            parts["pet_zip"].beam((middle_x, self.pivot[1], side*(half+.011)),
                                  (middle_x, self.pivot[1], side*(half+.014)), .004, sides=8)

    def shade_row(self, angle):
        x, y, z = self.pivot
        t = math.radians(angle)
        radius = PET_DOOR_RISE - .0035
        return [(x - radius*math.sin(phi)*math.sin(t), y + radius*math.sin(phi)*math.cos(t),
                 z - self.shade_span*math.cos(phi))
                for phi in (math.pi*i/PET_CROSS_SEGMENTS for i in range(PET_CROSS_SEGMENTS+1))]

    def shade(self, angles):
        """Sew one continuous shade between the ribs of the transverse fan hinge."""
        pieces = group("pet_crown")
        fabric = pieces["pet_crown"]
        for a, b in zip(angles, angles[1:]):
            # Two intermediate sections keep the skin near the circular rib sweep.
            rows = [self.shade_row(a+(b-a)*j/3) for j in range(4)]
            for fore, aft in zip(rows, rows[1:]):
                fabric.triangle(fore[0], fore[1], aft[1])
                for i in range(1, PET_CROSS_SEGMENTS-1):
                    fabric.quad(fore[i], fore[i+1], aft[i+1], aft[i])
                fabric.triangle(fore[-2], fore[-1], aft[-2])
        return pieces

    def bow(self, angle):
        parts = group("pet_hood_rib")
        parts["pet_hood_rib"].tube(self.shade_row(angle), .0028, (1, 0, 0), sides=6)
        return parts

    def door(self, entrance, rear, progress):
        """Take up each separate flap into an outward roll at its fixed hem."""
        rows = []
        front = entrance[0][1]
        outward = 1 if rear else -1
        # Gather the released sides inward first so they clear the zipper tape.
        retract = progress
        gather = math.sin(math.pi*progress/2)
        lift_off = .005*math.sin(math.pi*progress)
        for distance, closed in entrance:
            angle = 2*math.pi*distance
            extend = .009*(1-math.cos(angle)) + .008*distance
            lift = .008*math.sin(angle) + .007*distance
            row = []
            for (x, y, z), (nose, hem, hinge_z) in zip(closed, front):
                parked_z = hinge_z*(1-.08*distance)
                row.append((x*(1-retract)+(nose+outward*extend)*retract,
                            y*(1-retract)+(hem+lift)*retract+lift_off*distance,
                            z*(1-gather)+parked_z*gather))
            rows.append(row)

        pet_door = group("pet_screen", "pet_crown", "pet_zip_tape", "pet_zip")
        for strip, (fore, aft) in enumerate(zip(rows, rows[1:])):
            for i in range(PET_CROSS_SEGMENTS):
                is_edge = strip == len(rows)-2 or i in (0, PET_CROSS_SEGMENTS-1)
                if is_edge:
                    material = "pet_zip_tape"
                elif 4 <= i < PET_CROSS_SEGMENTS-4:
                    material = "pet_crown"
                else:
                    material = "pet_screen"
                pet_door[material].quad(fore[i], fore[i+1], aft[i+1], aft[i])
        for side in (-1, 1):
            x, y, z = rows[-1][PET_CROSS_SEGMENTS//2 + side]
            pet_door["pet_zip"].box((x+.0045*outward, y-.002 if rear else y+.003, z),
                                    (.008, .004, .011))
        return pet_door


def pet_panel_strip(geometry, fore, aft):
    for i in range(len(fore)-1):
        geometry.quad(fore[i], fore[i+1], aft[i+1], aft[i])


def pet_zip_outline(geometry, rows, radius):
    path = [*(row[0] for row in rows[:-1]), *rows[-1], *(row[-1] for row in reversed(rows[:-1]))]
    geometry.tube(path, radius, (0, 1, 0), sides=6)


def small_pet_canopy(parts, rim, motion):
    assembly = SmallPetCanopy(rim)
    parts.update(group("pet_crown", "pet_hood_rib", "pet_zip_tape", "pet_zip", "pet_pivot"))
    assembly.fixed_mesh(parts)
    angles = ((-1., -4., -7.), (-1., -10., -20.), (-1., -17., -34.))
    doors = [(rear, assembly.entrance(rear)) for rear in (False, True)]
    if motion is not None:
        motion["shade_frames"] = tuple(assembly.shade(pose) for pose in angles)
        motion["shade_bows"] = (assembly.pivot, assembly.bow(0), tuple(zip(*angles)))
        motion["door_frames"] = [tuple(assembly.door(entrance, rear, progress)
                                       for progress in (0., .23, .60, 1.))
                                 for rear, entrance in doors]
        return

    shapes = [assembly.shade(angles[-1]), *(assembly.bow(angle) for angle in angles[-1]),
              *(assembly.door(entrance, rear, 0.) for rear, entrance in doors)]
    for shape in shapes:
        for material, geometry in shape.items():
            target = parts.setdefault(material, Geometry())
            target.vertices.extend(geometry.vertices)
            target.normals.extend(geometry.normals)


def small_pet_cabin(motion):
    parts = group("small_pet_shell", "small_pet_rim", "pet_mesh", "upholstery")
    center = -.025
    # The long floor and upper collar belong to one continuous shell. Keep the
    # sides close until they clear the receivers, then ease toward the collar.
    sections = [(center, y, 0, length, width, radius) for y, length, width, radius in (
        (-.085, .320, .211, .042), (-.080, .328, .214, .045),
        (-.071, .332, .216, .048), (.035, .351, .216, .055),
        (.052, .357, .216, .056), (.060, .360, .222, .058),
        (.074, .364, .241, .060), (.091, .369, .270, .063),
        (.107, .374, .286, .064),
    )]
    rim = shell_loft(parts["small_pet_shell"], sections, inner=parts["upholstery"])
    collar = [rounded_loop(center, y, 0, length, width, radius) for y, length, width, radius in (
        (.096, .373, .282, .063), (.099, .380, .292, .067),
        (.106, .380, .292, .067), (.110, .374, .286, .064),
        (.110, .367, .279, .061), (.106, .367, .279, .061),
    )]
    for lower, upper in zip(collar, collar[1:]):
        joined_loops(parts["small_pet_rim"], lower, upper)
    rim_tube(parts["pet_mesh"], rim, .005)
    rounded_pad(parts["upholstery"], center, -.065, .294, .184, depth=.020, radius=.032)
    small_pet_canopy(parts, rim, motion)
    return parts


def pet_cabin(cabin_id, low, *, motion=None):
    if cabin_id == "S02":
        return small_pet_cabin(motion)
    length, width, center, rim_height, top = {
        "S03": (0.620, 0.441, -0.055, 0.181, 0.388),
        "S04": (0.706, 0.543, -0.060, 0.199, 0.422),
    }[cabin_id]
    parts = group("pet_fabric", "pet_mesh", "upholstery", "canopy_rib", "guard_release")
    height = rim_height + 0.028 if low else rim_height
    rim = shell_loft(parts["pet_fabric"], [
        (center, .045, 0, length - .061, width - .042, .050),
        (center, .070, 0, length - .026, width - .026, .065),
        (center, height, 0, length, width, 0.075),
    ], inner=parts["upholstery"])
    rim_tube(parts["pet_mesh"], rim, 0.005)
    rounded_pad(parts["upholstery"], center, .070, length - .079, width - .059, depth=.023)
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
