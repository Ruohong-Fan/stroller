"""Full-depth pet entry and a four-section telescoping walk deck."""

from __future__ import annotations

from dataclasses import dataclass
import math

from catalog_modeling import cap_loop, group, rounded_loop
from create_d02_double_seat import AXIS_Y, AXIS_Z, Geometry, MATERIALS, add_node, compose_rotations, mesh_node, rotation
from sized_pet_canopy import add_fixed_mesh_wall, rear_gate_frames


MATERIALS.update({
    "pet_ramp_tread": ([.113, .155, .145, 1], .02, .88),
    "pet_ramp_rail": ([.205, .244, .227, 1], .26, .47),
})

DOOR_SEAM = 11
TREAD_GAP = .006
TREAD_THICKNESS = .0045
STOP_OVERLAP = .043
FOOT_BOTTOM = -.024
ENTRY_SILL_RISE = .043
AXLE_GAP = .0025
REARWARD = rotation(AXIS_Y, 180)


def face_rear(v):
    """Turn gate-space points or normals 180° in the cabin floor plane."""
    x, y, z = v
    return (-x, y, -z)


def doorway_loop(loop, half_width):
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
        arc.append((x, y, z))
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
        target = parts.setdefault(material, Geometry())
        target.vertices.extend(transform(point, False) for point in geometry.vertices)
        target.normals.extend(transform(normal, True) for normal in geometry.normals)


@dataclass(frozen=True)
class PetRamp:
    pivot: tuple[float, float, float]
    header: tuple[float, float, float]
    half_width: float
    door: tuple

    @property
    def length(self):
        return .355 if self.half_width < .18 else .385

    @property
    def park(self):
        return (-self.length-.009, -.008, 0.)

    @staticmethod
    def attitude(angle):
        return compose_rotations(REARWARD, rotation(AXIS_Z, angle))

    def bridge(self):
        deck = group("pet_ramp_tread", "pet_ramp_rail")
        deck["pet_ramp_tread"].box((-self.length/2, -.002, 0.),
                                   (self.length, .004, 2*(self.half_width-.001)))
        for side in (-1, 1):
            deck["pet_ramp_rail"].box((-self.length/2, -.009, side*(self.half_width-.0016)),
                                      (self.length, .014, .0018))
        return deck

    def leaf_length(self, index):
        return self.length - (.027 + .008*index if index else 0.)

    def leaf(self, index):
        half = self.half_width - .003 - .0055*index
        start = .002 if not index else .020
        end = start + self.leaf_length(index)
        top = -TREAD_GAP * index
        deck = group("pet_ramp_tread", "pet_ramp_rail", "pet_bearing_pad")
        deck["pet_ramp_tread"].box((top-TREAD_THICKNESS/2, (start+end)/2, 0.),
                                   (TREAD_THICKNESS, end-start, 2*half))
        rail_end = end - (.009 if index == 3 else 0.)
        for side in (-1, 1):
            deck["pet_ramp_rail"].box((top-.0017, (start+rail_end)/2, side*(half-.002)),
                                      (.0048, rail_end-start, .004))
        for i in range(1, 12):
            position = start+(end-start)*i/12
            deck["pet_ramp_tread"].box((top+.00035, position, 0.),
                                       (.0015, .0025, 2*half-.023))
        if index == 3:
            deck["pet_bearing_pad"].side_cheek([
                (FOOT_BOTTOM, end-.014), (FOOT_BOTTOM, end),
                (FOOT_BOTTOM+.004, end), (top, end-.003), (top, end-.010),
            ], 0., 2*half)
        return deck

    def add_closed(self, parts):
        x, y, z = self.pivot
        merge_parts(parts, self.door[0], lambda v, _: v)
        merge_parts(parts, self.bridge(),
                    lambda v, n: v if n else (v[0]+x, v[1]+y, v[2]+z))
        px, py, pz = self.park
        for index in range(4):
            merge_parts(parts, self.leaf(index), lambda v, n:
                        (v[1], v[0], -v[2]) if n else (x+px+v[1], y+py+v[0], z+pz-v[2]))

    def deployment(self, node):
        """Slide a level landing past the bar before lowering the main tread."""
        x, y, _ = self.pivot
        bar = node.get("extras", {}).get("bearingX", x)
        bridge = max(.070, bar + .053 - x)
        qz, qw = node["rotation"][2:]
        body_angle = 2*math.atan2(qz, qw)
        hinge_x = x + bridge + AXLE_GAP
        height = node["translation"][1] + math.sin(body_angle)*hinge_x + math.cos(body_angle)*y
        length = self.leaf_length(3) + .020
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
        return bridge, 90. + math.degrees(angle+body_angle), tuple(draw)

def ramp_hull(parts, sections, half_width):
    """Make the same rounded envelope at both ends with a screened rear doorway."""
    gate_sections = [(*face_rear(section[:3]), *section[3:]) for section in sections]
    gate_parts = group("small_pet_shell", "upholstery", "small_pet_rim")
    ramp = _ramp_hull(gate_parts, gate_sections, half_width)
    merge_parts(parts, gate_parts, lambda v, _: face_rear(v))
    return rounded_loop(*sections[-1]), ramp


def _ramp_hull(parts, sections, half_width):
    bottom = sections[0][1]
    sill = bottom + ENTRY_SILL_RISE
    mesh_edge = bottom + .079
    a, b = sections[1:3]

    def section_at(height):
        u = (height-a[1])/(b[1]-a[1])
        return tuple(x+u*(y-x) for x, y in zip(a, b))

    sections = [*sections[:2], section_at(sill), section_at(mesh_edge), *sections[2:]]
    original = [rounded_loop(*section) for section in sections]
    outer = [doorway_loop(loop, half_width) for loop in original]
    inner = [doorway_loop(rounded_loop(
        x, y + (.010 if idx == 0 else 0.), z, length-.020, width-.020, radius-.010
    ), half_width) for idx, (x, y, z, length, width, radius) in enumerate(sections)]
    shell, liner, collar = (parts[name] for name in ("small_pet_shell", "upholstery", "small_pet_rim"))
    shell_sides(shell, outer[:4])
    shell_sides(liner, inner[:4], inward=True)
    post_offset = .157 if half_width < .18 else .112
    add_fixed_mesh_wall(parts, outer[3:], inner[3:], skip=DOOR_SEAM, post_offset=post_offset)
    # Close only the solid base rail. The narrow pocket above it is the exit
    # throat for the board stack stowed between the floor pan and the mat.
    for rings, geometry, inward in ((outer, shell, False), (inner, liner, True)):
        lower, upper = rings[:2]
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

    nose = outer[2][DOOR_SEAM][0]
    collar_x, collar_y, _ = original[-1][DOOR_SEAM]
    rows = [tuple(face_rear(ring[i]) for i in (DOOR_SEAM+1, DOOR_SEAM)) for ring in outer[2:]]
    rows[0] = tuple((x, y+.002, z) for x, y, z in rows[0])
    rear_x = tuple(-ring[DOOR_SEAM][0] for ring in original[2:])
    door = rear_gate_frames(rows, centerline=rear_x)
    return PetRamp(face_rear((nose, sill, 0.)), face_rear((collar_x, collar_y-.002, 0.)), half_width, door)


def add_ramp(cabin, design):
    nodes = cabin.doc["nodes"]
    bridge, angle, travel = design.deployment(nodes[cabin.root])
    door = cabin.add_part("RampScreenDoor", design.door[0], morphs=[design.door[1]], indexed=True)
    drawer = cabin.add_part("RampBridge", design.bridge(), indexed=True,
                            translation=design.pivot, children=[])
    pivot = add_node(cabin.doc, name=cabin.name + "_RampPivot", translation=design.park,
                     rotation=design.attitude(90.), children=[])
    nodes[drawer]["children"].append(pivot)
    parts = []
    for index, suffix in enumerate(("Gate", "InnerLeaf", "MiddleLeaf", "ToeLeaf")):
        part = mesh_node(cabin.doc, cabin.binary, cabin.name + "_Ramp" + suffix,
                         design.leaf(index), indexed=True)
        nodes[pivot]["children"].append(part)
        parts.append(part)
    x, y, z = design.pivot
    tracks = [
        (door, "weights", (0., .16, 1.), ((0.,), (1.,), (1.,))),
        (drawer, "translation", (0., .16, .38, 1.),
         (design.pivot, design.pivot, (x+bridge, y, z), (x+bridge, y, z))),
        (pivot, "translation", (0., .36, .62, .66, 1.),
         (design.park, design.park, (AXLE_GAP, -.008, 0.), (AXLE_GAP, 0., 0.), (AXLE_GAP, 0., 0.))),
        (pivot, "rotation", (0., .66, .80, 1.),
         tuple(design.attitude(a) for a in (90., 90., angle, angle))),
    ]
    for part, amount in zip(parts[1:], travel):
        tracks.append((part, "translation", (0., .80, 1.),
                       ((0., 0., 0.), (0., 0., 0.), (0., amount, 0.))))
    cabin.control("ramp", "后坡道门", ("锁闭", "放下"), 0, tracks,
                  transition_ms=1200, frame_on_change=True)
