"""Full-depth pet entry and a four-section telescoping walk deck."""

from __future__ import annotations

from dataclasses import dataclass
import math

from catalog_modeling import cap_loop, group, rounded_loop
from create_d02_double_seat import AXIS_Y, AXIS_Z, Geometry, MATERIALS, add_node, compose_rotations, mesh_node, rotation
from sized_pet_canopy import add_fixed_mesh_wall


MATERIALS.update({
    "pet_ramp_tread": ([.113, .155, .145, 1], .02, .88),
    "pet_ramp_rail": ([.205, .244, .227, 1], .26, .47),
})

DOOR_SEAM = 11
TREAD_GAP = .006
TREAD_THICKNESS = .0045
STOP_OVERLAP = .043
FOOT_BOTTOM = -.024
REAR_LANDING_EXTENSION = .119
REARWARD = rotation(AXIS_Y, 180)


def face_rear(v):
    """Turn gate-space points or normals 180° in the cabin floor plane."""
    x, y, z = v
    return (-x, y, -z)


def doorway_loop(loop, half_width, jamb_return=0.):
    """Keep both corners of the gate end, terminating at the two jambs."""
    corner = [loop[6]]
    for a, b in zip(loop[6:12], loop[7:13]):
        if b[2] <= half_width:
            fraction = (a[2] - half_width) / (a[2] - b[2])
            corner.append(tuple(u + fraction * (v-u) for u, v in zip(a, b)))
            break
        corner.append(b)
    distance = [0.]
    for a, b in zip(corner, corner[1:]):
        distance.append(distance[-1] + math.dist(a, b))
    arc = []
    for step in range(6):
        goal = step * distance[-1] / 5
        idx = next(i for i, end in enumerate(distance[1:]) if goal <= end + 1e-12)
        u = (goal - distance[idx]) / (distance[idx+1] - distance[idx])
        x, y, z = (a + u*(b-a) for a, b in zip(corner[idx], corner[idx+1]))
        arc.append((x - jamb_return * max(0, step - 2) / 3, y, z))
    return [*loop[:6], *arc, *((x, y, -z) for x, y, z in reversed(arc)), *loop[18:]]


def shell_sides(geometry, rings, *, inward=False):
    for lower, upper in zip(rings, rings[1:]):
        for i, (a, b) in enumerate(zip(lower, upper)):
            if i == DOOR_SEAM:
                continue
            j = (i+1) % len(lower)
            face = (a, b, upper[j], lower[j])
            geometry.quad(*(reversed(face) if inward else face))


def merge_parts(parts, source, transform):
    for material, geometry in source.items():
        target = parts[material]
        target.vertices.extend(transform(point, False) for point in geometry.vertices)
        target.normals.extend(transform(normal, True) for normal in geometry.normals)


@dataclass(frozen=True)
class PetRamp:
    pivot: tuple[float, float, float]
    closed_angle: float
    length: float
    half_width: float

    @property
    def header(self):
        angle = math.radians(self.closed_angle)
        x, y, z = self.pivot
        return (x + math.sin(angle)*self.length, y + math.cos(angle)*self.length, z)

    @staticmethod
    def attitude(angle):
        return compose_rotations(REARWARD, rotation(AXIS_Z, angle))

    def leaf_length(self, index):
        return self.length - .045 - .010*(index-1)

    def leaf(self, index):
        half = self.half_width - .003 - .0055*index
        start = .002 if not index else .034
        end = self.length if not index else start + self.leaf_length(index)
        top = -TREAD_GAP * index
        deck = group("small_pet_shell", "small_pet_rim", "pet_ramp_tread", "pet_ramp_rail", "pet_bearing_pad")
        if index:
            deck["pet_ramp_tread"].box((top-TREAD_THICKNESS/2, (start+end)/2, 0.),
                                       (TREAD_THICKNESS, end-start, 2*half))
        else:
            # The leading toe blends into the sill; the thicker fascia hides
            # the retracted leaves when the gate is upright.
            deck["pet_ramp_tread"].side_cheek([
                (top-.002, start), (top-TREAD_THICKNESS, start+.014),
                (top-TREAD_THICKNESS, end), (top, end), (top, start),
            ], 0., 2*half)
            fascia_end = end - .005
            deck["small_pet_shell"].box((-.0265, (.040+fascia_end)/2, 0.),
                                       (.003, fascia_end-.040, 2*half))
            deck["small_pet_rim"].box((-.002, end-.003, 0.), (.004, .007, 2*half))
            deck["small_pet_rim"].box((-.028, end-.029, 0.), (.005, .018, .066))
            deck["pet_ramp_rail"].box((-.032, end-.029, 0.), (.004, .006, .042))

        rail_end = end - (.009 if index == 3 else 0.)
        for sign in (-1, 1):
            deck["pet_ramp_rail"].box((top-.0024, (start+rail_end)/2, sign*(half-.0022)),
                                      (.0068, rail_end-start, .0044))
            if index == 0:
                deck["small_pet_rim"].box((-.014, (start+end)/2+.015, sign*(half-.00225)),
                                          (.025, end-start-.031, .0045))
        for i in range(1, 12):
            position = start + (end-start)*i/12
            deck["pet_ramp_tread"].box((top+.00035, position, 0.),
                                       (.0015, .0025, 2*half-.023))
        if index == 3:
            deck["pet_bearing_pad"].side_cheek([
                (FOOT_BOTTOM, end-.014), (FOOT_BOTTOM, end),
                (FOOT_BOTTOM+.004, end), (top, end-.003), (top, end-.010),
            ], 0., 2*half)
        return deck

    def add_closed(self, parts):
        angle = math.radians(self.closed_angle)
        c, s = math.cos(angle), math.sin(angle)

        def transform(v, normal):
            x, y, z = v
            tx, ty, tz = (0., 0., 0.) if normal else self.pivot
            return (tx-c*x+s*y, ty+s*x+c*y, tz-z)

        for index in range(4):
            merge_parts(parts, self.leaf(index), transform)

    def deployment(self, node):
        """Return the rotation and telescoping stroke after the gate clears the sill."""
        x, y, _ = self.pivot
        qz, qw = node["rotation"][2:]
        body_angle = 2*math.atan2(qz, qw)
        height = node["translation"][1] + math.sin(body_angle)*x + math.cos(body_angle)*y
        length = self.leaf_length(3) + .034
        max_strokes = tuple(self.leaf_length(i)-STOP_OVERLAP for i in range(1, 4))
        max_run = length + sum(max_strokes)
        angle = max(math.radians(24), math.asin(
            min(1., height / math.hypot(max_run, FOOT_BOTTOM))
        ) + math.atan2(FOOT_BOTTOM, max_run))
        run = (height + math.cos(angle)*FOOT_BOTTOM) / math.sin(angle)
        extension = min(1., (run-length) / sum(max_strokes))
        draw = []
        for stroke in max_strokes:
            draw.append((draw[-1] if draw else 0.) + extension*stroke)
        return 90. + math.degrees(angle+body_angle), tuple(draw)


def ramp_hull(parts, sections, half_width, *, gate_drop=0.):
    """Make a lined shell with an uninterrupted floor and a rear doorway."""
    gate_sections = [(*face_rear(section[:3]), *section[3:]) for section in sections]
    gate_parts = group("small_pet_shell", "upholstery", "small_pet_rim")
    ramp = _ramp_hull(gate_parts, gate_sections, half_width, gate_drop)
    for material, geometry in gate_parts.items():
        target = parts.setdefault(material, Geometry())
        target.vertices.extend(face_rear(v) for v in geometry.vertices)
        target.normals.extend(face_rear(n) for n in geometry.normals)
    return rounded_loop(*sections[-1]), ramp


def _ramp_hull(parts, sections, half_width, gate_drop):
    bottom = sections[0][1]
    sill = bottom + .0355
    a, b = sections[1:3]
    u = (sill-a[1]) / (b[1]-a[1])
    threshold = tuple(x+u*(y-x) for x, y in zip(a, b))
    sections = [*sections[:2], threshold, *sections[2:]]
    # Carry the floor edge aft of the rear crossbar and draw the upper rim
    # forward over it. The locked gate follows this rear wall profile.
    sections = [
        (x - aft / 2, y, z, length + aft, width, radius)
        for (x, y, z, length, width, radius), aft in zip(
            sections, (REAR_LANDING_EXTENSION, REAR_LANDING_EXTENSION,
                       REAR_LANDING_EXTENSION, .033, .021, 0.)
        )
    ]
    original = [rounded_loop(*section) for section in sections]
    # Seal the angled door through the waist without moving the sidewalls.
    returns = (0., 0., 0., .010, .010, 0.)
    outer = [doorway_loop(loop, half_width, lip) for loop, lip in zip(original, returns)]
    inner = [doorway_loop(rounded_loop(
        x, y + (.010 if idx == 0 else 0.), z, length-.020, width-.020, radius-.010
    ), half_width, returns[idx]) for idx, (x, y, z, length, width, radius) in enumerate(sections)]
    shell, liner, collar = (parts[name] for name in ("small_pet_shell", "upholstery", "small_pet_rim"))
    shell_sides(shell, outer[:-1])
    shell_sides(liner, inner[:-1], inward=True)
    add_fixed_mesh_wall(parts, outer[-2], outer[-1], skip=DOOR_SEAM)
    for rings, geometry, inward in ((outer, shell, False), (inner, liner, True)):
        for lower, upper in zip(rings[:2], rings[1:3]):
            face = (lower[DOOR_SEAM], upper[DOOR_SEAM], upper[DOOR_SEAM+1], lower[DOOR_SEAM+1])
            geometry.quad(*(reversed(face) if inward else face))
    for i in range(len(outer[-1])):
        if i == DOOR_SEAM:
            continue
        j = (i+1) % len(outer[-1])
        shell.quad(outer[-1][i], inner[-1][i], inner[-1][j], outer[-1][j])
        collar.beam(outer[-1][i], outer[-1][j], .005, sides=8)
    for i in (DOOR_SEAM, DOOR_SEAM+1):
        for lo, hi in zip(range(2, len(outer)-1), range(3, len(outer))):
            face = (outer[lo][i], inner[lo][i], inner[hi][i], outer[hi][i])
            collar.quad(*(reversed(face) if i == DOOR_SEAM else face))
    cap_loop(shell, outer[0])
    cap_loop(liner, inner[0], top=True)

    nose = outer[2][DOOR_SEAM][0]-.005
    collar_x, collar_y, _ = outer[-1][DOOR_SEAM]
    head = collar_x+.017
    shoulder = collar_y-.002-gate_drop
    length = math.hypot(head-nose, shoulder-sill)
    closed_angle = math.degrees(math.atan2(nose-head, shoulder-sill))
    ramp = PetRamp(face_rear((nose, sill, 0.)), closed_angle, length, half_width)

    collar.side_cheek([
        (nose+.003, sill), (nose+.057, sill-.003),
        (nose+.057, sill-.009), (nose+.003, sill-.009),
    ], 0, 2*half_width)
    for side in (-1, 1):
        collar.beam((nose, sill-.002, side*(half_width-.001)),
                    (nose, sill-.002, side*(half_width+.009)), .009, sides=10)
    return ramp


def add_ramp(cabin, design):
    nodes = cabin.doc["nodes"]
    angle, travel = design.deployment(nodes[cabin.root])
    pivot = add_node(cabin.doc, name=cabin.name + "_RampPivot", translation=design.pivot,
                     rotation=design.attitude(design.closed_angle), children=[])
    nodes[cabin.root].setdefault("children", []).append(pivot)
    parts = []
    for index, suffix in enumerate(("Gate", "InnerLeaf", "MiddleLeaf", "ToeLeaf")):
        part = mesh_node(cabin.doc, cabin.binary, cabin.name + "_Ramp" + suffix,
                         design.leaf(index), indexed=True)
        nodes[pivot]["children"].append(part)
        parts.append(part)
    tracks = [(pivot, "rotation", (0., .48, 1.),
               tuple(design.attitude(a) for a in (design.closed_angle, angle, angle)))]
    for part, amount in zip(parts[1:], travel):
        tracks.append((part, "translation", (0., .48, 1.),
                       ((0., 0., 0.), (0., 0., 0.), (0., amount, 0.))))
    cabin.control("ramp", "后坡道门", ("锁闭", "放下"), 0, tracks,
                  transition_ms=1000, frame_on_change=True)
