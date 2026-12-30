"""
Small independent simulation of the light, to test Dr.TVAM. It only uses numpy with double precision, and there are no random numbers.
"""
import numpy as np


class Cylinder:
    """Around the z axis, open at the top and the bottom"""
    def __init__(self, radius, height=np.inf):
        self.radius, self.height = radius, height

    def intersect(self, o, d, minimum):
        a, b, c = (d[:, :2]**2).sum(1), (o[:, :2] * d[:, :2]).sum(1), (o[:, :2]**2).sum(1) - self.radius**2
        with np.errstate(divide='ignore', invalid='ignore'):
            root = np.sqrt(b**2 - a * c)
            t = np.stack([(-b - root) / a, (-b + root) / a])
            valid = (t > minimum) & (np.abs(o[:, 2] + t * d[:, 2]) <= self.height / 2)
        t = np.where(valid, t, np.inf).min(axis=0)
        normal = (o + np.where(np.isfinite(t), t, 0)[:, None] * d) / self.radius
        normal[:, 2] = 0
        return t, normal


class Mesh:
    """Triangles with shape [n, 3, 3]. The normals show outwards."""
    def __init__(self, triangles):
        self.a, b, c = np.moveaxis(np.asarray(triangles, dtype=np.float64), 1, 0)
        self.ab, self.ac = b - self.a, c - self.a
        self.n = np.cross(self.ab, self.ac)

    def intersect(self, o, d, minimum):
        d, oa = d[:, None], o[:, None] - self.a
        with np.errstate(divide='ignore', invalid='ignore'):
            inv = -1 / (d * self.n).sum(-1)
            t = (oa * self.n).sum(-1) * inv
            cross = np.cross(oa, d)
            u, v = (self.ac * cross).sum(-1) * inv, -(self.ab * cross).sum(-1) * inv
            t = np.where((u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12) & (t > minimum), t, np.inf)
        nearest = t.argmin(axis=1)
        return t[np.arange(len(t)), nearest], (self.n / np.linalg.norm(self.n, axis=1, keepdims=True))[nearest]


def box(size, center=(0, 0, 0)):
    triangles = []
    for axis in range(3):
        for side in (-1, 1):
            corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])[::side]
            corners = np.roll(np.insert(corners, 0, side, axis=1), axis, axis=1) * np.array(size) / 2 + center
            triangles += [corners[[0, 1, 2]], corners[[0, 2, 3]]]
    return np.array(triangles)


def surfaces(vial):
    """
    List of (shape, refractive index outside, refractive index inside, resin outside, resin inside) for the configuration of a vial.
    The refractive indices of a black surface are `None`.
    """
    n = vial['medium'].get('ior', 1.)
    n_out = vial.get('ior_surrounding', 1.)
    height = vial.get('height', 100. if vial['type'] == 'square' else 40.)
    if vial['type'] == 'index_matched':
        return [(Cylinder(vial['r'], height), 1., 1., False, True)]
    if vial['type'] == 'cylindrical':
        glass = vial.get('ior', 1.5)
        return [(Cylinder(vial['r_ext'], height), n_out, glass, False, False), (Cylinder(vial['r_int'], height), glass, n, False, True)]
    if vial['type'] == 'square':
        glass, a, b = vial.get('ior', 1.5), vial['w_ext'], vial['w_int']
        return [(Mesh(box([a, a, height])), n_out, glass, False, False), (Mesh(box([b, b, 0.9 * height])), glass, n, False, True)]
    outer, inner, inside = vial.get('ior_outer', 1.5), vial.get('ior_inner', 1.5), vial['ior_inside_inner']
    return [(Cylinder(vial['r_ext_outer'], height), n_out, outer, False, False),
            (Cylinder(vial['r_int_outer'], height), outer, n, False, True),
            (Cylinder(vial['r_ext_inner'], height), n, inner, True, False),
            (Cylinder(vial['r_int_inner'], height), inner, inside, False, False)]


def rays(projector, patterns, samples=1):
    """Origin, direction and power of all rays. The projector rotates around the z axis, and the first pixel is at the top left."""
    n, h, w = patterns.shape
    pixel, distance, kind = projector['pixel_size'], projector['distance'], projector['type']
    index = np.stack(np.nonzero(patterns), axis=1)
    power = patterns[tuple(index.T)] * pixel**2 / samples
    k, j, i = np.repeat(index, samples, axis=0).T
    # Evenly distributed positions on the pixel and the aperture: R4 sequence, or the center for a single sample
    g = 1.1673039782614187
    s = (0.5 + np.arange(len(k))[:, None] * g**-np.arange(1., 5.)) % 1 if samples > 1 else np.full((len(k), 4), 0.5)
    angle = 2 * np.pi * k / n * (-1 if projector.get('clockwise') else 1)
    zero = np.zeros(len(k))
    forward = -np.stack([np.cos(angle), np.sin(angle), zero], axis=1)
    right, up = np.stack([-np.sin(angle), np.cos(angle), zero], axis=1), np.array([0., 0., 1.])
    in_plane = lambda x, y: x[:, None] * right + y[:, None] * up
    position = in_plane((i + s[:, 0] - w / 2) * pixel, (h / 2 - j - s[:, 1]) * pixel)
    if kind == 'collimated':
        return position - distance * forward, forward, np.repeat(power, samples)
    radius, phi = projector['aperture_radius'] * np.sqrt(s[:, 2]), 2 * np.pi * s[:, 3]
    aperture = in_plane(radius * np.cos(phi), radius * np.sin(phi)) if samples > 1 else 0 * position
    focus = projector['focus_distance'] * forward
    # The position of the pixel is only relevant in the focal plane for the lens
    origin = aperture + (position if kind == 'telecentric' else 0)
    direction = position + focus - origin
    return origin - distance * forward, direction / np.linalg.norm(direction, axis=1, keepdims=True), np.repeat(power, samples)


def refract(d, normal, n_out, n_in):
    """Refracted and reflected direction, and the transmitted part of unpolarized light (Snell, Fresnel). The normal shows outwards."""
    cos = (d * normal).sum(1)
    n1, n2 = np.where(cos < 0, n_out, n_in), np.where(cos < 0, n_in, n_out)
    tangent, cos_i = d - cos[:, None] * normal, np.abs(cos)
    cos_t = np.sqrt(np.maximum(1 - (n1 / n2)**2 * (1 - cos_i**2), 0))
    r_s = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
    r_p = (n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)
    transmitted = np.where(cos_t > 0, 1 - (r_s**2 + r_p**2) / 2, 0)
    return (n1 / n2)[:, None] * tangent + (np.sign(cos) * cos_t)[:, None] * normal, d - 2 * cos[:, None] * normal, transmitted


def simulate(vial, projector, patterns, center, size, res, samples=1, obstacles=(), reflections=False):
    """
    Dose of the patterns [n_patterns, resy, resx] with shape [resz, resy, resx]. `obstacles` are further surfaces, see `surfaces`.
    The light which is reflected by the surfaces is lost, or simulated as well with `reflections`.
    """
    shapes = [*surfaces(vial), *obstacles]
    sigma, res = vial['medium']['extinction'], np.array(res)
    center, size = np.array(center, dtype=float), np.array(size, dtype=float)
    lower, voxel = center - size / 2, size / res
    dose = np.zeros(np.prod(res))
    minimum = 1e-10 * projector['distance']

    o, d, power = rays(projector, np.asarray(patterns, dtype=np.float64), samples)
    in_resin, limit = np.zeros(len(o), dtype=bool), (1e-4 if reflections else 1e-7) * power.max()
    # All rays reach their next surface in each iteration
    while len(o) > 0:
        hits = [shape.intersect(o, d, minimum) for shape, *_ in shapes]
        nearest = np.argmin([t for t, _ in hits], axis=0)
        t, normal = [np.choose(nearest if i == 0 else nearest[:, None], [hit[i] for hit in hits]) for i in range(2)]

        for first in range(0, len(o), 2**15):
            part = np.arange(first, min(first + 2**15, len(o)))
            part = part[in_resin[part]]
            # Split the segments at all planes between the voxels. Each part belongs to the voxel at its center.
            with np.errstate(divide='ignore', invalid='ignore'):
                planes = [(lower[a] + np.arange(res[a] + 1) * voxel[a] - o[part, a, None]) / d[part, a, None] for a in range(3)]
            planes = np.nan_to_num(np.concatenate(planes, axis=1), nan=0., posinf=1e300, neginf=-1e300)
            ends = [np.zeros((len(part), 1)), np.minimum(t[part, None], 1e3 * projector['distance'])]
            planes = np.sort(np.concatenate([np.clip(planes, *ends), *ends], axis=1), axis=1)
            points = o[part, None] + 0.5 * (planes[:, 1:] + planes[:, :-1])[..., None] * d[part, None]
            index = np.floor((points - lower) / voxel)
            inside = np.all((index >= 0) & (index < res), axis=-1)
            x, y, z = index[inside].astype(int).T
            absorbed = power[part, None] * -np.diff(np.exp(-sigma * planes))
            dose += np.bincount(x + res[0] * (y + res[1] * z), absorbed[inside], minlength=len(dose))

        power = power * np.where(in_resin, np.exp(-sigma * t), 1)
        lost = ~np.isfinite(t) | np.array([shape[1] is None for shape in shapes])[nearest]
        o, d, power, nearest, normal, was_in_resin = [x[~lost] for x in (o + np.where(lost, 0, t)[:, None] * d, d, power, nearest, normal, in_resin)]
        properties = np.array([[x or 0. for x in shape[1:]] for shape in shapes])[nearest]
        enters = (d * normal).sum(1) < 0
        refracted, reflected, transmitted = refract(d, normal, properties[:, 0], properties[:, 1])
        in_resin = np.where(enters, properties[:, 3], properties[:, 2]) > 0
        d, new_power = refracted, power * transmitted
        if reflections:
            o, d, in_resin = np.concatenate([o, o]), np.concatenate([d, reflected]), np.concatenate([in_resin, was_in_resin])
            new_power = np.concatenate([new_power, power * (1 - transmitted)])
        o, d, power, in_resin = [x[new_power > limit] for x in (o, d, new_power, in_resin)]
    return dose.reshape(res[::-1]) / np.prod(voxel)
