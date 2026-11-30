"""Rim-mounted, roll-back ventilation hoods for the two deep pet pods."""

from bisect import bisect_right
import math

from catalog_modeling import group


# The low roof keeps the full crown over the entrance and flattens under the
# rear cabin. Both profiles use the same screen flanks and stitched crown.
LOW_PROFILE = (
    (0., 0.), (.08, .53), (.19, .91), (.25, 1.), (.33, .78),
    (.40, .67), (.46, .55), (.53, .43), (.70, .22), (.91, .15), (1., 0.),
)
CROSS_BANDS = (0., .020, .11, .21, .31, .42, .58, .69, .79, .89, .980, 1.)


def interpolate(samples, x):
    i = min(len(samples) - 2, max(0, bisect_right(samples, (x, math.inf)) - 1))
    (left, a), (right, b) = samples[i:i+2]
    return a + (b-a) * (x-left) / (right-left)


class SizedPetCanopy:
    def __init__(self, rim, low, ramp):
        side = {}
        for x, y, z in rim:
            section = round(x, 8)
            side[section] = max(abs(z), side.get(section, 0.))
        self.side = tuple(sorted(side.items()))
        self.front, self.rear = self.side[0][0], self.side[-1][0]
        self.length = self.rear - self.front
        self.height = rim[0][1]
        self.low = low
        self.full_rise = self.length * (.262 if low else .332)
        # The zipper overlap meets the ramp header set back from the collar.
        self.front_overlap = ramp.pivot[0] - math.sin(math.radians(ramp.closed_angle)) * ramp.length - self.front
        self.rows = sorted({
            0., .005/self.length, .994, 1., .08, .19, .25, .33, .40, .46,
            .53, .70, .91,
            *((x-self.front)/self.length for x, _ in self.side),
        })

    def spread(self, t, detent):
        if detent == 0:
            # Gather the released cloth into a low, continuous roll at the
            # rear hem. The creases flatten as the hood is drawn forward.
            return .052/self.length, .003 + .010 * (1-t) * (.55+.45*math.cos(8*math.pi*t))
        if detent == 1:
            mid_rise = .061 if self.low else .128
            return .56, mid_rise * (.69 + .31*math.sin(math.pi*t)) * (1-t)**.65
        if self.low:
            return 1., self.full_rise * interpolate(LOW_PROFILE, t)
        return 1., self.full_rise * (math.sin(math.pi*t)**.83) * (1.065-.13*t)

    def mesh_row(self, t, detent):
        reach, rise = self.spread(t, detent)
        x = self.rear - self.length * reach * (1-t)
        half = interpolate(self.side, x) - .0015
        return [(x, self.height + .002 + rise * math.sin(math.pi*u), -half * math.cos(math.pi*u))
                for u in CROSS_BANDS]

    @staticmethod
    def strand(mesh, a, b, c, d, *, across=False):
        """Add a fine thread on a screen cell without an extra lattice behind it."""
        def between(p, q, t):
            x, y, z = (u + (v-u)*t for u, v in zip(p, q))
            return x, y+.00055, z
        start, stop = .482, .518
        bridge = between(a, c, start), between(a, c, stop)
        left, right = (d, b) if across else (b, d)
        near = between(a, left, start), between(a, left, stop)
        far = between(right, c, start), between(right, c, stop)
        # The two strips follow the triangulated panel across its diagonal.
        mesh.quad(near[0], near[1], bridge[1], bridge[0])
        mesh.quad(bridge[0], bridge[1], far[1], far[0])

    def frame(self, detent):
        parts = group("pet_screen", "pet_crown", "pet_zip_tape", "pet_zip", "pet_mesh")
        rows = [self.mesh_row(t, detent) for t in self.rows]
        for j, (front, rear) in enumerate(zip(rows, rows[1:])):
            end_tape = self.rows[j+1] <= .0051/self.length or self.rows[j] >= .994
            for i in range(len(CROSS_BANDS)-1):
                edge = i in (0, len(CROSS_BANDS)-2)
                crown = .30 <= CROSS_BANDS[i] <= .59
                material = "pet_zip_tape" if end_tape or edge else "pet_crown" if crown else "pet_screen"
                corners = front[i], front[i+1], rear[i+1], rear[i]
                parts[material].quad(*corners)
                if material == "pet_screen":
                    span = self.rows[j+1] - self.rows[j]
                    if i in (1, 2, 8, 9) and span > .014:
                        self.strand(parts["pet_mesh"], *corners)
                    if span > .043:
                        self.strand(parts["pet_mesh"], *corners, across=True)
        # The overlapping zipper welt moves with the hood and meets the top
        # of the ramp when closed. It retracts clear of the jamb with the hood.
        hem = rows[0]
        overlap, drop = (self.front_overlap, .0038) if detent == 2 else (.005, .001)
        inner = [(x + overlap, y - drop, z) for x, y, z in hem]
        for i in range(len(hem)-1):
            parts["pet_zip_tape"].quad(hem[i], hem[i+1], inner[i+1], inner[i])
        x, y, z = rows[1][3]
        parts["pet_zip"].box((x+.004, y+.0025, z), (.009, .004, .009))
        return parts
