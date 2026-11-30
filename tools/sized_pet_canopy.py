"""Fixed vent panels and a flat zip-and-roll roof for the deep pet pods."""

from bisect import bisect_right
import math

from catalog_modeling import group
from create_d02_double_seat import Geometry, MATERIALS


MATERIALS.update({
    "pet_vent_mesh": ([.12, .18, .17, 1], 0, .91),
})


def between(a, b, t):
    return tuple(u + (v - u) * t for u, v in zip(a, b))


def weave_panel(parts, rows, across=None, along=None):
    """Fill an aperture with strands and geometry-free openings between them."""
    mesh = parts.setdefault("pet_vent_mesh", Geometry())
    width = max(math.dist(*row) for row in rows)
    distances = [0.]
    for front, rear in zip(rows, rows[1:]):
        distances.append(distances[-1] + (math.dist(front[0], rear[0]) + math.dist(front[1], rear[1])) / 2)
    length = distances[-1]
    across = max(1, round(width / .016)) if across is None else across
    along = max(1, round(length / .016)) if along is None else along

    def row_at(travel):
        i = min(len(rows) - 2, max(0, bisect_right(distances, travel) - 1))
        scale = (travel - distances[i]) / max(1e-9, distances[i + 1] - distances[i])
        return tuple(between(a, b, scale) for a, b in zip(rows[i], rows[i + 1]))

    for column in range(1, across):
        t = column / across
        half = min(.00048 / max(width, .001), .33 / across)
        for (a, b), (d, c) in zip(rows, rows[1:]):
            mesh.quad(between(a, b, t - half), between(a, b, t + half),
                      between(d, c, t + half), between(d, c, t - half))
    for row in range(1, along):
        t = length * row / along
        half = min(.00048, length / along * .33)
        a, b = row_at(t - half)
        d, c = row_at(t + half)
        mesh.quad(a, b, c, d)


def connect_panel(geometry, rows, *, inward=False):
    for (a, b), (d, c) in zip(rows, rows[1:]):
        face = (a, b, c, d)
        geometry.quad(*(reversed(face) if inward else face))


def inset_panel(rows, offset):
    return [(between(a, b, offset), between(a, b, 1 - offset)) for a, b in rows]


def panel_border(rows, amount):
    def cap_at(a, b):
        return tuple(between(u, v, min(.3, amount / max(.001, math.dist(u, v))))
                     for u, v in zip(a, b))
    return [cap_at(rows[0], rows[1]), *rows[1:-1], cap_at(rows[-1], rows[-2])]


def mesh_bays(rows, post_offset):
    """Split a long side at two matching molded load-transfer jambs."""
    a, b = rows[-1]
    if post_offset is None or abs(a[0] - b[0]) < .18:
        return [rows]
    center = (a[0]+b[0]) / 2
    lo, hi = center-post_offset, center+post_offset
    cuts = (lo-.014, lo+.014, hi-.014, hi+.014)
    if a[0] > b[0]:
        cuts = tuple(reversed(cuts))
    bays = [[] for _ in range(len(cuts) + 1)]
    for left, right in rows:
        boundary = [left, *(between(left, right, (x-left[0])/(right[0]-left[0])) for x in cuts), right]
        for bay, pair in zip(bays, zip(boundary, boundary[1:])):
            bay.append(pair)
    return bays


def add_fixed_mesh_wall(parts, outer_rings, inner_rings, *, skip, post_offset=None):
    """Replace each long body face center with a measured, lined aperture."""
    shell, liner, collar = (parts[key] for key in ("small_pet_shell", "upholstery", "small_pet_rim"))
    contour = len(outer_rings[0])
    for i in range(contour):
        if i == skip:
            continue
        j = (i + 1) % contour
        outside = [(ring[i], ring[j]) for ring in outer_rings]
        inside = [(ring[i], ring[j]) for ring in inner_rings]
        if math.dist(*outside[-1]) < .18:
            connect_panel(shell, outside)
            connect_panel(liner, inside, inward=True)
            continue

        aperture = []
        for geometry, face, inward in ((shell, outside, False), (liner, inside, True)):
            offset = .014 / math.dist(*face[-1])
            inset = inset_panel(face, offset)
            opening = panel_border(inset, .010)
            aperture.append(opening)
            connect_panel(geometry, [(a, b) for (a, _), (b, _) in zip(face, inset)], inward=inward)
            connect_panel(geometry, [(a, b) for (_, a), (_, b) in zip(inset, face)], inward=inward)
            connect_panel(geometry, [inset[0], opening[0]], inward=inward)
            connect_panel(geometry, [opening[-1], inset[-1]], inward=inward)

        outside_bays, inside_bays = [mesh_bays(rows, post_offset) for rows in aperture]
        for index, (source, backing) in enumerate(zip(outside_bays, inside_bays)):
            if index % 2:
                connect_panel(shell, source)
                connect_panel(liner, backing, inward=True)
                continue
            weave_panel(parts, source)
            for side in (0, 1):
                connect_panel(collar, [(a[side], b[side]) for a, b in zip(source, backing)], inward=not side)
            for end in (0, -1):
                connect_panel(collar, [source[end], backing[end]], inward=end == 0)


def rear_gate_frames(rows, *, centerline=None):
    """Roll the two halves away from their center zipper to the rear jambs."""
    # Carry the same bottom border line across from the fixed front wall.
    mesh_y = rows[1][0][1] + .010
    centerline = ([row[0][0] for row in rows] if centerline is None else centerline)
    samples = list(zip(rows, centerline))
    keep = [samples[0]]
    for (a, xa), (b, xb), (c, xc) in zip(samples, samples[1:], samples[2:]):
        fraction = (b[0][1] - a[0][1]) / (c[0][1] - a[0][1])
        deviation = max(math.dist(q, between(u, v, fraction)) for u, q, v in zip(a, b, c))
        if max(deviation, abs(xb - xa - (xc - xa)*fraction)) >= .0003:
            keep.append((b, xb))
    keep.append(samples[-1])
    rows, centerline = zip(*keep)
    width = max(math.dist(*row) for row in rows)
    height = sum(math.dist(a[0], b[0]) for a, b in zip(rows, rows[1:]))
    across = max(4, round(width / .032))
    along = max(3, round(height / .016))
    bottom_y, top_y = rows[0][0][1], rows[-1][0][1]
    frames = []
    for opened in (False, True):
        parts = group("pet_vent_mesh", "pet_zip_tape", "pet_zip", "pet_crown")
        for side in (0, 1):
            jamb_run, center_run = [], []
            for row, center_x in zip(rows, centerline):
                jamb = row[side]
                reach = -.014 if opened else math.dist(*row) / 2 - .001
                leading = between(jamb, row[1 - side], reach / math.dist(*row))
                bend = between(jamb, leading, .22)
                if opened:
                    drop = .005 * (jamb[1] - bottom_y) / (top_y - bottom_y)
                    bend = (bend[0] + .011, bend[1] - drop, bend[2])
                    leading = (leading[0] + .011, leading[1] - drop, leading[2])
                else:
                    bend = (center_x, bend[1], bend[2])
                    leading = (center_x, leading[1], leading[2])
                jamb_run.append((jamb, bend))
                center_run.append((bend, leading))
            for i, panel in enumerate((jamb_run, center_run)):
                tape = parts["pet_zip_tape"]
                trimmed = []
                for a, b in panel:
                    offset = min(.26, (.002 if opened else .004) / max(.001, math.dist(a, b)))
                    if i == 0:
                        trimmed.append((between(a, b, offset), b))
                    else:
                        trimmed.append((a, between(b, a, offset)))
                screen = panel_border(trimmed, .006)
                edge = next(n for n, row in enumerate(trimmed) if min(p[1] for p in row) > mesh_y)
                hem_top = tuple(between(a, b, (mesh_y - a[1]) / (b[1] - a[1]))
                                for a, b in zip(trimmed[edge - 1], trimmed[edge]))
                screen = [hem_top, *screen[edge:]]
                weave_panel(parts, screen, 3 if i == 0 else across - 3, along)
                if i == 0:
                    connect_panel(tape, [(a, b) for (a, _), (b, _) in zip(panel, trimmed)])
                else:
                    connect_panel(tape, [(a, b) for (_, a), (_, b) in zip(trimmed, panel)])
                connect_panel(tape, [trimmed[0], screen[0]])
                connect_panel(tape, [screen[-1], trimmed[-1]])
            # Closed, the small leading hem reads as the pair of zipper tapes.
            # Open, the same hem contains the rolled screen alongside the jamb.
            radius = .009 if opened else .0015
            hem = [row[1] for row in center_run]
            parts["pet_crown"].tube(hem, radius, (1, 0, 0), sides=10, capped=False)
            pull = between(hem[0], hem[-1], .22 if opened else .82)
            if side:
                parts["pet_zip"].box(pull, (.004, .014, .006))
        frames.append(parts)
    return tuple(frames)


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
        tape = parts["pet_zip_tape"]
        thread = parts["pet_vent_mesh"]
        rows = []
        for t in self.rows:
            x = self.front + (stop - self.front) * t
            half = self.half_width(x) - .0015
            z = [-half, -half + .0045, half - .0045, half]
            rows.append([(x, self.height, width) for width in z])
        for front, rear in zip(rows, rows[1:]):
            tape.quad(front[0], front[1], rear[1], rear[0])
            tape.quad(front[2], front[3], rear[3], rear[2])
        y = self.height
        half = min(self.half_max, self.half_width(stop)) - .006
        for i in range(1, 31):
            z = half * (i / 15.5 - 1)
            low = self.strand_end(self.front_profile, abs(z) + .0055)
            high = min(stop, self.strand_end(self.rear_profile, abs(z) + .0055))
            thread.quad((low, y, z - .00042), (low, y, z + .00042),
                        (high, y, z + .00042), (high, y, z - .00042))
        for i in range(1, 32):
            x = self.front + (stop - self.front) * i / 32
            half = self.half_width(x) - .0055
            width = max(.00007, (stop - self.front) * .00064)
            thread.quad((x - width, y, -half), (x - width, y, half),
                        (x + width, y, half), (x + width, y, -half))

    def frame(self, detent):
        parts = group("pet_vent_mesh", "pet_zip_tape", "pet_zip", "pet_crown")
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
        weave_panel(parts, [upper, tuple(seam)], 23, 1)
        parts["pet_zip_tape"].quad(*seam, *reversed(lower))
        for sign in (-1, 1):
            # A matched low-profile zipper pull sits at each long edge.
            parts["pet_zip_tape"].box((x, y, sign * (half - .005)),
                                      (2.12 * radius, 2.1 * radius, .013))
            parts["pet_zip"].box((x + .001, y + radius + .0011, sign * (half - .005)),
                                 (.009, .0025, .007))
        return parts
