"""Common mounting and cloth shell geometry for the static cabin catalogue."""

from __future__ import annotations

import math

from create_d02_double_seat import (
    AXIS_Z, D02_LAND_Y, Geometry, MATERIALS, STANDARD_MOUNT_Z, add_side_mount,
    add_width_adapter, insert_shoe, mesh_node, port_position, rotation,
)
from universal_mount import _points


MATERIALS.update({
    "pet_fabric": ([0.135, 0.230, 0.206, 1], 0, 0.82),
    "pet_mesh": ([0.062, 0.106, 0.100, 1], 0, 0.94),
    "pet_bearing_pad": ([0.21, 0.29, 0.26, 1], 0, 0.78),
    "small_pet_shell": ([0.055, 0.069, 0.074, 1], 0, 0.82),
    "small_pet_rim": ([0.104, 0.124, 0.127, 1], 0.12, 0.58),
    "cargo_fabric": ([0.266, 0.235, 0.177, 1], 0, 0.88),
    "cargo_edge": ([0.127, 0.150, 0.144, 1], 0.06, 0.66),
    "bassinet_fabric": ([0.255, 0.315, 0.344, 1], 0, 0.85),
    "liner": ([0.68, 0.68, 0.59, 1], 0, 0.92),
    "carrier_shell": ([0.123, 0.154, 0.183, 1], 0.13, 0.55),
})

WIDE_ADAPTER_CABINS = {"S05", "S06", "S07"}
PET_LOAD_CABINS = {"S03", "S04"}
DUAL_DOCK_CABINS = PET_LOAD_CABINS | {"S11", "S12"}
SMALL_PET_BODY_LIFT = 0.060
BODY_MOUNTS = {
    "S01": (0.130, 0.142), "S02": (0.062, 0.132),
    "S05": (0.031, 0.191), "S06": (0.076, 0.171),
    "S07": (0.080, 0.153), "S08": (0.140, 0.213),
    "S09": (0.140, 0.248), "S10": (0.072, 0.256),
    "S11": (0.063, 0.183), "S12": (0.060, 0.248),
    "S13": (0.080, 0.191), "S14": (0.080, 0.245),
    "S15": (0.053, 0.124),
}


def rounded_loop(x, y, z, length, width, radius, *, segments=5):
    """Sample a rounded rectangle in the horizontal plane."""
    dx = length / 2 - radius
    dz = width / 2 - radius
    return [
        (x + sx * dx + radius * math.cos(angle),
         y,
         z + sz * dz + radius * math.sin(angle))
        for corner, (sx, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))
        for angle in (
            math.pi / 2 * (corner + i / segments) for i in range(segments + 1)
        )
    ]


def joined_loops(geometry, lower, upper, *, inward=False):
    for i in range(len(lower)):
        j = (i + 1) % len(lower)
        face = (lower[i], upper[i], upper[j], lower[j])
        geometry.quad(*(reversed(face) if inward else face))


def cap_loop(geometry, ring, *, top=False):
    center = tuple(sum(p[axis] for p in ring) / len(ring) for axis in range(3))
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        geometry.triangle(center, ring[j if top else i], ring[i if top else j])


def shell_loft(geometry, sections, *, thickness=0.010, inner=None):
    """Join shaped cross sections into a lined container with an open top."""
    if inner is None:
        inner = geometry
    outer_rings = [rounded_loop(*section) for section in sections]
    inner_rings = [
        rounded_loop(x, y + thickness if i == 0 else y, z,
                     length - 2 * thickness, width - 2 * thickness,
                     max(0.005, radius - thickness))
        for i, (x, y, z, length, width, radius) in enumerate(sections)
    ]
    for lower, upper in zip(outer_rings, outer_rings[1:]):
        joined_loops(geometry, lower, upper)
    for lower, upper in zip(inner_rings, inner_rings[1:]):
        joined_loops(inner, lower, upper, inward=True)
    joined_loops(geometry, outer_rings[-1], inner_rings[-1])
    cap_loop(geometry, outer_rings[0])
    cap_loop(inner, inner_rings[0], top=True)
    return outer_rings[-1]


def rim_tube(geometry, loop, radius):
    # Short beams close the loop with no discontinuity at the glTF seam.
    for a, b in zip(loop, [*loop[1:], loop[0]]):
        geometry.beam(a, b, radius, sides=8)


def group(*materials):
    return {material: Geometry() for material in materials}


def attach(doc, binary, name, groups, anchor, level, *, indexed=False, **metadata):
    """Place a static module authored in the chassis coordinate system."""
    angle, ground = level
    c, s = math.cos(angle), math.sin(angle)
    x, y = anchor
    node = mesh_node(doc, binary, name, groups, indexed=indexed,
                     translation=(c*x - s*y, s*x + c*y - ground, 0.0),
                     rotation=rotation(AXIS_Z, math.degrees(angle)),
                     **({"extras": metadata} if metadata else {}))
    doc["scenes"][doc.get("scene", 0)]["nodes"].append(node)
    return node


def mount_pair(groups, span, target, *, shoe=True):
    """Use two centered shoes with low, thick returns to the body rails."""
    dx, dy, half_body = target
    for side in (-1, 1):
        if shoe:
            insert_shoe(groups["mount_shoe"], groups["mount_pin"], side, span)
        pickup = (0, D02_LAND_Y + 0.011, side * span)
        landing = (dx, dy, side * half_body)
        groups["mounts"].box(pickup, (0.060, 0.022, 0.034))
        if math.dist(pickup, landing) > 0.010:
            groups["mount_cheek"].beam(pickup, landing, 0.023, sides=12)
        groups["mount_cheek"].box(landing, (0.075, 0.027, 0.033))


def pet_side_mounts(span, edge, *, rim_drop=0.):
    """Bridge each receiver directly into the molded bowl wall."""
    docks = group("mount_cheek", "mounts", "mount_shoe", "mount_pin")
    for side in (-1, 1):
        insert_shoe(docks["mount_shoe"], docks["mount_pin"], side, span)
        docks["mounts"].box((0., D02_LAND_Y + .010, side * span), (.056, .020, .040))
        docks["mount_cheek"].box((0., D02_LAND_Y + .011, side * (edge + span) / 2),
                                  (.052, .020, span - edge + .023))
        if rim_drop:
            docks["mount_cheek"].box((0., D02_LAND_Y + .002 - rim_drop / 2, side * edge),
                                      (.052, rim_drop + .014, .023))
    return docks


def pet_floor_landing(doc, binary, level):
    """Return the top of the existing rear crossbar in chassis coordinates."""
    bar = next(node for node in doc["nodes"] if node.get("name", "").split(".")[0] == "V46_rearbar")
    angle, ground = level
    c, s = math.cos(angle), math.sin(angle)
    return max(((c*x + s*(y + ground), -s*x + c*(y + ground))
                for x, y, _ in _points(doc, binary, bar)), key=lambda point: point[1])


def pet_floor_return(shell, cabin_id, bar_x):
    """Continue the molded floor beneath the rear wall to the crossbar."""
    from catalog_cabin_geometry import pet_bowl_floor

    center, floor_y, _, length, width, radius = pet_bowl_floor(cabin_id)
    rear = center + length / 2
    if bar_x + .008 <= rear:
        return
    # The raised aft face leaves room for the crossbar to move out from
    # under the floor as the captured cabin begins to fold.
    shell.side_cheek([
        (rear - radius, floor_y + .037), (bar_x + .023, floor_y + .014),
        (bar_x + .006, floor_y), (rear - radius, floor_y),
    ], 0., width * .57)


def add_static_cabin(doc, binary, name, cabin_id, width, centers, level, station,
                     *, shift=(0, 0), profile="standard"):
    from catalog_cabin_geometry import cabin_geometry, pet_bowl_floor, pet_cabin

    mount = port_position(centers, station)
    span = abs(centers[station, 1][2])
    if width == 650 and cabin_id in WIDE_ADAPTER_CABINS:
        add_width_adapter(doc, binary, station, centers)
        span = STANDARD_MOUNT_Z

    dx, dy = shift
    mounts = group("mount_cheek", "mounts", "mount_shoe", "mount_pin")
    bearing = {}
    if cabin_id in PET_LOAD_CABINS:
        floor = pet_bowl_floor(cabin_id)
        bar_x, bar_y = pet_floor_landing(doc, binary, level)
        # A tiny glTF rounding allowance keeps coplanar CAD surfaces separate.
        dy = bar_y - mount[1] - floor[1] + .000002
        bar_x -= mount[0] + dx
        body_groups = pet_cabin(cabin_id, profile == "low")
        pet_floor_return(body_groups["small_pet_shell"], cabin_id, bar_x)
        bearing = {"bearingMember": "V46_rearbar", "bearingX": bar_x}
        single = name.endswith("_Cabin")
        edge = .225 if cabin_id == "S03" else .275 if single else .270
        mounts = pet_side_mounts(span, edge, rim_drop=.028 if single and cabin_id == "S03" else 0.)
    else:
        body_groups = cabin_geometry(cabin_id, width, profile)
    if cabin_id == "S05" and not any(shift):
        add_side_mount(*(mounts[key] for key in ("mount_cheek", "mounts", "mount_shoe", "mount_pin")))
    elif cabin_id not in PET_LOAD_CABINS:
        pickup_y, pickup_z = BODY_MOUNTS[cabin_id]
        if cabin_id == "S15" and profile == "paired":
            pickup_z = 0.105
        # The small pod's straight sidewall passes over the receiver, so the
        # shoe can sit directly against the side without a fore-aft bracket.
        mount_pair(mounts, span, (0 if cabin_id == "S02" else dx, dy + pickup_y, pickup_z))
    attach(doc, binary, name + "_Mount_" + station, mounts, mount, level, station=station)
    return attach(doc, binary, name, body_groups, (mount[0] + dx, mount[1] + dy),
                  level, indexed=cabin_id == "S02" or cabin_id in PET_LOAD_CABINS,
                  cabinId=cabin_id, station=station, profile=profile, **bearing)


def add_aux_mount(doc, binary, name, centers, level, station, target):
    mount = port_position(centers, station)
    mounts = group("mount_cheek", "mounts", "mount_shoe", "mount_pin")
    x, y, half_width = target
    mount_pair(mounts, abs(centers[station, 1][2]),
               (x - mount[0], y - mount[1], half_width))
    return attach(doc, binary, name, mounts, mount, level, station=station)


def add_load_docks(doc, binary, name, cabin_id, width, centers, level, primary, shift):
    """Lock the second pair of shoes into the frame and tie them to the cabin floor rails."""
    if cabin_id in PET_LOAD_CABINS:
        span = abs(centers["L", 1][2])
        edge = .194 if cabin_id == "S03" else .248
        return attach(doc, binary, name + "_Mount_L", pet_side_mounts(span, edge),
                      port_position(centers, "L"), level, station="L")
    x, y = port_position(centers, primary)
    dx, dy = shift
    low_x, _ = port_position(centers, "L")
    floor_height, half_body, forward_end = {
        "S11": (.018, .214 if width == 550 else .243, -.310),
        "S12": (.018, .260, -.310),
    }[cabin_id]
    # Place the return as vertically as the cabin's underside permits.
    cabin_x = min(-.052, max(forward_end, low_x - x - dx))
    return add_aux_mount(doc, binary, name + "_Mount_L", centers, level,
                         "L", (x + dx + cabin_x, y + dy + floor_height, half_body))
