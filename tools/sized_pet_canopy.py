"""Fixed vent panels and a flat zip-and-roll roof for the deep pet pods."""

from bisect import bisect_right
import math

from catalog_modeling import group
from create_d02_double_seat import Geometry, MATERIALS, cross, sub, unit


MATERIALS.update({
    "pet_vent_mesh": ([.17, .23, .22, .25], 0, .94),
    "pet_vent_thread": ([.09, .13, .12, 1], 0, .91),
})


def between(a, b, t):
    return tuple(u + (v - u) * t for u, v in zip(a, b))


def weave_panel(parts, corners, across, along):
    """Lay warp and weft onto one tensioned screen panel."""
    screen, thread = parts["pet_vent_mesh"], parts["pet_vent_thread"]
    a, b, c, d = corners
    screen.quad(a, b, c, d)
    offset = unit(cross(sub(b, a), sub(d, a)))
    a, b, c, d = [tuple(value + .00024 * n for value, n in zip(point, offset)) for point in corners]
    for i in range(1, across):
        t = i / across
        span = .023 / across
        thread.quad(between(a, b, t - span), between(a, b, t + span),
                    between(d, c, t + span), between(d, c, t - span))
    for i in range(1, along):
        t = i / along
        span = .023 / along
        thread.quad(between(a, d, t - span), between(b, c, t - span),
                    between(b, c, t + span), between(a, d, t + span))


def add_fixed_mesh_wall(parts, lower, upper, *, skip):
    """Sew the fixed front and side mesh between the bowl and the collar."""
    for material in ("pet_vent_mesh", "pet_vent_thread", "pet_zip_tape", "small_pet_rim"):
        parts.setdefault(material, Geometry())
    for i, (a, d) in enumerate(zip(lower, upper)):
        if i == skip:
            continue
        j = (i + 1) % len(lower)
        b, c = lower[j], upper[j]
        across = max(1, round(math.dist(d, c) / .017))
        along = max(2, round(math.dist(a, d) / .019))
        weave_panel(parts, (a, b, c, d), across, along)
        tape = .004 / (d[1] - a[1])
        parts["pet_zip_tape"].quad(a, b, between(b, c, tape), between(a, d, tape))
        parts["small_pet_rim"].beam(a, b, .003, sides=6)
        if abs(c[0] - d[0]) > .20:
            for t in (.075, .925):
                parts["small_pet_rim"].beam(between(a, b, t), between(d, c, t), .005, sides=8)


class SizedPetCanopy:
    def __init__(self, rim, ramp):
        side = {}
        for x, _, z in rim:
            section = round(x, 8)
            side[section] = max(abs(z), side.get(section, 0.))
        self.side = tuple(sorted(side.items()))
        self.front, self.rear = self.side[0][0], self.side[-1][0]
        self.length = self.rear - self.front
        self.height = rim[0][1] + .0015
        self.header = ramp.header
        self.half_gate = ramp.half_width
        self.rows = tuple((x - self.front) / self.length for x, _ in self.side)
        half_max = max(z for _, z in self.side)
        self.front_profile = tuple((z, x) for x, z in self.side if x <= self.front + .0751)
        self.rear_profile = tuple((z, x) for x, z in reversed(self.side) if x >= self.rear - .0751)
        self.half_max = half_max

    def half_width(self, x):
        i = min(len(self.side) - 2, max(0, bisect_right(self.side, (x, math.inf)) - 1))
        (left, a), (right, b) = self.side[i:i + 2]
        return a + (b - a) * (x - left) / (right - left)

    @staticmethod
    def strand_end(profile, z):
        for (inner, a), (outer, b) in zip(profile, profile[1:]):
            if inner <= z < outer:
                return a + (b - a) * (z - inner) / (outer - inner)
        return profile[0][1] if z < profile[0][0] else profile[-1][1]

    def sheet(self, parts, stop):
        cover = parts["pet_vent_mesh"]
        tape = parts["pet_zip_tape"]
        thread = parts["pet_vent_thread"]
        rows = []
        for t in self.rows:
            x = self.front + (stop - self.front) * t
            half = self.half_width(x) - .0015
            z = [-half, -half + .0045, half - .0045, half]
            rows.append([(x, self.height, width) for width in z])
        for front, rear in zip(rows, rows[1:]):
            tape.quad(front[0], front[1], rear[1], rear[0])
            cover.quad(front[1], front[2], rear[2], rear[1])
            tape.quad(front[2], front[3], rear[3], rear[2])
        y = self.height + .00024
        half = min(self.half_max, self.half_width(stop)) - .006
        for i in range(1, 27):
            z = half * (i / 13.5 - 1)
            low = self.strand_end(self.front_profile, abs(z) + .0055)
            high = min(stop, self.strand_end(self.rear_profile, abs(z) + .0055))
            thread.quad((low, y, z - .00042), (low, y, z + .00042),
                        (high, y, z + .00042), (high, y, z - .00042))
        for i in range(1, 26):
            x = self.front + (stop - self.front) * i / 26
            half = self.half_width(x) - .0055
            width = max(.00007, (stop - self.front) * .00064)
            thread.quad((x - width, y, -half), (x - width, y, half),
                        (x + width, y, half), (x + width, y, -half))

    def frame(self, detent):
        parts = group("pet_vent_mesh", "pet_vent_thread", "pet_zip_tape", "pet_zip", "pet_crown")
        stop = (self.front + .051, self.front + self.length * .52, self.rear - .002)[detent]
        self.sheet(parts, stop)
        half = self.half_width(stop) - .003
        radius = (.014, .010, .0018)[detent]
        # The loose panel winds onto its travelling hem and parks at the front.
        x, y = stop - radius * .20, self.height + radius * .75
        parts["pet_crown"].beam((x, y, -half), (x, y, half), radius, sides=14)
        header_x, header_y, _ = self.header
        edge_x, edge_y = ((header_x, header_y + .0008) if detent == 2
                          else (stop - .002, self.height + .0004))
        half_hem = min(half, self.half_gate - .003)
        upper = ((stop, self.height, -half_hem), (stop, self.height, half_hem))
        lower = ((edge_x, edge_y, -half_hem), (edge_x, edge_y, half_hem))
        # The narrow rear apron joins the locked gate. It rolls up with the
        # roof and can accommodate the lower gate header beneath an upper seat.
        seam = [between(a, b, .86) for a, b in zip(upper, lower)]
        weave_panel(parts, (*upper, *reversed(seam)), 21, 1)
        parts["pet_zip_tape"].quad(*seam, *reversed(lower))
        for sign in (-1, 1):
            # A matched low-profile zipper pull sits at each long edge.
            parts["pet_zip_tape"].box((x, y, sign * (half - .005)),
                                      (2.12 * radius, 2.1 * radius, .013))
            parts["pet_zip"].box((x + .001, y + radius + .0011, sign * (half - .005)),
                                 (.009, .0025, .007))
        return parts
