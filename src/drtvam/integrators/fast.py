from __future__ import annotations as __annotations__ # Delayed parsing of type annotations
import mitsuba as mi
import drjit as dr
import numpy as np
from .volume import VolumeIntegrator

# How it works
# ------------
#
# If the light of a collimated projector passes a vial which does not change along z (e.g. a cylinder), then
#
#   1. each ray stays in one slice of the volume,
#   2. all the rows of a pattern follow the same path in the xy plane.
#
# So, one row of rays per pattern is traced through the scene. That happens with the loop of the general integrator, hence
# the physics is the same. All other rows only differ by their intensity and by the slice.
#
# A packet consists of `PACKET` neighbouring slices, which are processed together:
#
#   - Backward (one value per pixel): follow each ray through the voxel grid and sum up what it reads. No atomics required.
#   - Primal (one value per voxel): following the rays would require atomic additions, which are the bottleneck of the
#     general integrator. Instead, each voxel sums up the rays which cross it. There are two ways to find those rays:
#       - `_RayTable`: If the vial is round, all patterns have the same paths, they are only rotated. So, a small 2D table
#         stores which rays are close to each position, and the weights are calculated on the fly.
#       - Otherwise (e.g. square vials), the rays and their weights are stored in a sparse matrix, which is the same for all
#         the slices.
#
# Primal and backward use the same paths and weights, so they are the transpose of each other.

# Number of slices which are processed together. A power of two, such that Dr.Jit can use packet memory operations
PACKET = 8
# The same for `_RayTable`, where the weights are more expensive
PACKET_TABLE = 16
# The voxels are sorted in tiles of 8 x 4 voxels, and a tile is processed by one warp of the GPU.
# The k-th matrix entries of all voxels of a tile are contiguous in memory.
TILE = 32
# Pixels or rays which are not used
INVALID = 0xffffffff
# A ray which is parallel to the grid can be exactly between two voxels. Due to rounding errors, both of them or none could be
# hit. So if a component of the direction is smaller than `PARALLEL`, it is set to 0, and the ray is moved by `SHIFT` times the
# size of the grid. This is slightly more than the rounding errors. It has to be the same in all methods.
PARALLEL = 1e-6
SHIFT = 4e-6
# Memory limits in bytes. If the matrix is larger, it is split and calculated again for each rendering.
MAX_MATRIX_SIZE = 2 * 2**30
MAX_BLOCK_SIZE = 2**29


class _PathRecorder:
    """
    Pretends to be a sensor, but only stores the segments of the paths within the medium. Segment `i` of the ray `r` is
    stored at `i * n_rays + r`.
    """
    def __init__(self, n_rays, max_segments):
        self.n_rays = n_rays
        self.max_segments = max_segments
        self.count = dr.zeros(mi.UInt32, n_rays)
        size = n_rays * max_segments
        self.origin = dr.zeros(mi.Point2f, size)
        self.direction = dr.zeros(mi.Vector2f, size)
        self.length = dr.zeros(mi.Float, size)
        self.attenuation = dr.zeros(mi.Float, size)
        self.data = dr.zeros(mi.TensorXf, (1, 1, 1, 1))

    # Interface of the film
    def film(self):
        return self

    def develop(self):
        return self.data

    # Interface of the sensor
    def accumulate(self, ray, emitted, inside_target, attenuation, t_prev, n_scat, maxt, mei, sampler,
                   active=True, δL=None, mode=dr.ADMode.Primal):
        ray_idx = dr.arange(mi.UInt32, self.n_rays)
        segment = dr.scatter_inc(self.count, ray_idx, active)
        active = active & (segment < self.max_segments)
        idx = segment * self.n_rays + ray_idx
        dr.scatter(self.origin, mi.Point2f(ray.o.x, ray.o.y), idx, active)
        dr.scatter(self.direction, mi.Vector2f(ray.d.x, ray.d.y), idx, active)
        dr.scatter(self.length, maxt, idx, active)
        dr.scatter(self.attenuation, attenuation[0], idx, active)
        return mi.Float(0.), mi.Spectrum(0.), mi.Spectrum(0.)


    def arrays(self):
        return [self.count, *self.origin, *self.direction, self.length, self.attenuation]


def _to_list(vector):
    return [float(x) for x in np.array(vector).ravel()]


def _is_same(a, b):
    """Whether two lists of arrays are bitwise equal"""
    if any(type(x) != type(y) or dr.width(x) != dr.width(y) for x, y in zip(a, b)):
        return False
    return all(dr.all(x == y)[0] for x, y in zip(a, b))


class _Grid:
    """The voxel grid. In the xy plane, the voxels are sorted in tiles."""
    def __init__(self, sensor):
        self.res = sensor.resolution()
        *corner, self.zmin = _to_list(sensor.bbox.min)
        self.zmax = _to_list(sensor.bbox.max)[2]
        *voxel_size, self.voxel_size_z = _to_list(sensor.voxel_size)
        self.min, self.voxel_size = mi.ScalarPoint2f(corner), mi.ScalarVector2f(voxel_size)
        self.tiles_x = (self.res.x + 7) // 8
        self.n_tiles = self.tiles_x * ((self.res.y + 3) // 4)
        self.shift = SHIFT * max(abs(x) for x in (*corner, *_to_list(sensor.bbox.max)[:2]))
        # Including the padding of the tiles
        self.size = self.n_tiles * TILE

    def index(self, x, y):
        return (((y >> 2) * self.tiles_x + (x >> 3)) << 5) + ((y & 3) << 3) + (x & 7)

    def center(self, index):
        """Center of the voxel with the index `index`"""
        tile = index >> 5
        tile_y = tile // self.tiles_x
        x = ((tile - tile_y * self.tiles_x) << 3) + (index & 7)
        y = (tile_y << 2) + ((index >> 3) & 3)
        return self.min + self.voxel_size * (mi.Point2f(mi.Float(x), mi.Float(y)) + 0.5)

    def key(self):
        return (*self.res, *self.min, *self.voxel_size)


class _Paths:
    """The parts of the paths within the medium and the voxel grid. All arrays are evaluated."""
    def __init__(self, origin, direction, length, attenuation, row, pattern, ray_row, n_rows):
        self.origin, self.direction, self.length, self.attenuation = origin, direction, length, attenuation
        # Several segments can belong to the same row of the packed patterns
        self.row = row
        self.pattern = pattern
        # Row of each ray, or INVALID
        self.ray_row = ray_row
        self.n_rows = n_rows
        self.size = dr.width(row)

    def arrays(self):
        return [*self.origin, *self.direction, self.length, self.attenuation, self.row, self.pattern]


class _RayTable:
    """
    Seen from the projector, all patterns have the same paths if the vial is round. In this coordinate system `(u, v)`, the
    light moves (approximately) along `u`. For each cell of a grid in this system, the table stores which paths are close to it.

    Use `create`, which returns `None` if the vial is not round.
    """
    # Size of a cell in voxels
    CELL = 0.5
    # An entry of the table is `first << COUNT_BITS | count`
    COUNT_BITS = 10

    @staticmethod
    def create(recorder, directions, grid):
        """`directions` contains the direction of the light of each pattern, before it reaches the vial"""
        n, n_segments = directions.shape[1], recorder.max_segments
        w = recorder.n_rays // n
        c, s = directions[:, None, :, None]
        array = lambda x: x.numpy().astype(np.float64).reshape(n_segments, n, w)
        ox, oy, dx, dy = [array(x) for x in (*recorder.origin, *recorder.direction)]
        ou, ov, du, dv = c * ox + s * oy, c * oy - s * ox, c * dx + s * dy, c * dy - s * dx

        # The rays are represented by direction, distance to the center, and position of the start
        paths = np.stack([du, dv, ov * du - ou * dv, ou * du + ov * dv, array(recorder.length), array(recorder.attenuation)])
        median = np.median(paths, axis=2)
        count = recorder.count.numpy().reshape(n, w)
        median_count = np.median(count, axis=0)
        used = np.arange(n_segments)[:, None] < median_count
        # Mitsuba slightly moves the ray after each surface, and this depends on the angle
        tol = 4 * mi.math.RayEpsilon * (1 + max(np.abs(ox).max(), np.abs(oy).max()))
        outliers = np.any((np.abs(paths - median[:, :, None]) > tol) & used[:, None], axis=(0, 1)) | (count != median_count)
        # The errors are amplified if a ray almost misses one of the surfaces
        if np.mean(outliers) > 0.05 or np.any(median[0, used] < 0.1):
            return None
        return _RayTable(median, used, directions, grid)

    def __init__(self, paths, used, directions, grid):
        n_segments, self.w = used.shape
        self.n = directions.shape[1]
        self.directions = mi.Float(directions.T.ravel())

        # The same paths for all the patterns, such that primal and backward are consistent
        self.recorder = recorder = _PathRecorder.__new__(_PathRecorder)
        recorder.n_rays, recorder.max_segments = self.n * self.w, n_segments
        c, s = directions[:, None, :, None]
        du, dv, p, start, length, attenuation = paths[:, :, None]
        ou, ov = start * du - p * dv, start * dv + p * du
        array = lambda x: mi.Float(np.broadcast_to(x, (n_segments, self.n, self.w)).ravel())
        recorder.count = mi.UInt32(np.broadcast_to(used.sum(axis=0), (self.n, self.w)).ravel().astype(np.uint32))
        recorder.origin = mi.Point2f(array(c * ou - s * ov), array(s * ou + c * ov))
        recorder.direction = mi.Vector2f(array(c * du - s * dv), array(s * du + c * dv))
        recorder.length, recorder.attenuation = array(length), array(attenuation)

        segment, column = np.nonzero(used & (paths[5] > 0))
        paths = paths[:, segment, column]
        # Each path needs 2 x 4 values
        geometry = mi.Float(paths[:4].T.ravel())
        optics = mi.Float(np.stack([paths[4], paths[5], *np.zeros((2, column.size))]).T.ravel())
        self._build(grid, column.size, paths[0].min(initial=1.), geometry, optics, mi.UInt32(column.astype(np.uint32)))

    def _build(self, grid, n_paths, min_du, geometry, optics, column):
        # Including the padding of the tiles
        res = 8 * grid.tiles_x, 4 * (grid.n_tiles // grid.tiles_x)
        corners = np.array([[grid.min[i] + k * res[i] * grid.voxel_size[i] for k in (0, 1)] for i in (0, 1)])
        self.radius = float(np.linalg.norm(np.abs(corners).max(axis=1))) + max(grid.voxel_size)
        self.cell = self.CELL * max(grid.voxel_size)
        self.size = int(np.ceil(2 * self.radius / self.cell)) + 1
        self.valid = n_paths > 0
        if not self.valid:
            return

        # A path is relevant if it touches a voxel whose center is within the cell
        margin = 0.5 * float(np.linalg.norm(grid.voxel_size)) + (np.sqrt(0.5) + 0.01) * self.cell
        # Loop over all the paths, the cells along u, and the closest ones along v
        n_v = int(np.ceil(2 * margin / min_du / self.cell)) + 1
        idx = dr.arange(mi.UInt32, n_paths * self.size * n_v)
        path = idx // (self.size * n_v)
        idx -= path * (self.size * n_v)
        i_u = idx // n_v
        du, dv, p, start = dr.gather(mi.Vector4f, geometry, path)
        length = dr.gather(mi.Float, optics, 4 * path)
        u = (mi.Float(i_u) + 0.5) * self.cell - self.radius
        i_v = mi.Int32(dr.ceil(((p + u * dv - margin) / du + self.radius) / self.cell - 0.5)) + mi.Int32(idx - i_u * n_v)
        v = (mi.Float(i_v) + 0.5) * self.cell - self.radius
        t = u * du + v * dv - start
        active = (dr.abs(p - (v * du - u * dv)) <= margin) & (t >= -margin) & (t <= length + margin) & \
            (i_v >= 0) & (i_v < self.size)
        cell = mi.UInt32(i_v) * self.size + i_u

        n_cells = self.size**2
        first, last = dr.full(mi.UInt32, INVALID, n_cells), dr.zeros(mi.UInt32, n_cells)
        count = dr.zeros(mi.UInt32, n_cells)
        dr.scatter_reduce(dr.ReduceOp.Min, first, path, cell, active)
        dr.scatter_reduce(dr.ReduceOp.Max, last, path, cell, active)
        dr.scatter_add(count, mi.UInt32(1), cell, active)
        dr.eval(first, last, count, cell, path, active)

        # Usually, the paths are contiguous. If they cross each other (caustics), append a copy of them to the list
        copied = (count > 0) & (last - first + 1 != count)
        n_copied = dr.select(copied, count, 0)
        position = n_paths + dr.prefix_sum(n_copied)
        first = dr.select(copied, position, dr.select(count > 0, first, 0))
        order = dr.arange(mi.UInt32, n_paths + int(dr.sum(n_copied)[0]))
        dr.eval(position, first, order)
        active &= dr.gather(mi.Bool, copied, cell, active)
        dr.scatter(order, path, dr.scatter_inc(position, cell, active), active)

        self.valid = dr.width(order) < 2**(32 - self.COUNT_BITS) and dr.max(count)[0] < 2**self.COUNT_BITS
        self.table = (first << self.COUNT_BITS) | count
        self.geometry = dr.ravel(dr.gather(mi.Vector4f, geometry, order))
        optics = dr.gather(mi.Vector4f, optics, order)
        optics.z = dr.reinterpret_array(mi.Float, dr.gather(mi.UInt32, column, order))
        self.optics = dr.ravel(optics)
        dr.eval(self.table, self.geometry, self.optics)

    @dr.syntax
    def backproject(self, grid, patterns, n_packets, sigma_t):
        """Returns the packed volume"""
        idx = dr.arange(mi.UInt32, n_packets * grid.size)
        packet = idx // grid.size
        x, y = grid.center(idx - packet * grid.size)
        half_x, half_y = 0.5 * grid.voxel_size
        n = dr.opaque(mi.UInt32, self.n)

        dose = dr.zeros(mi.ArrayXf, (PACKET_TABLE, dr.width(idx)))
        pattern = mi.UInt32(0)
        while dr.hint(pattern < n, label="Patterns"):
            c, s = dr.gather(mi.Vector2f, self.directions, pattern)
            u, v = c * x + s * y, c * y - s * x
            i_u, i_v = mi.UInt32((u + self.radius) / self.cell), mi.UInt32((v + self.radius) / self.cell)
            entry = dr.gather(mi.UInt32, self.table, i_v * self.size + i_u)
            i = entry >> self.COUNT_BITS
            end = i + (entry & (2**self.COUNT_BITS - 1))
            row = (packet * self.n + pattern) * self.w

            while dr.hint(i < end, label="Rays"):
                du, dv, p, start = dr.gather(mi.Vector4f, self.geometry, i)
                length, attenuation, column, _ = dr.gather(mi.Vector4f, self.optics, i)
                # The point of the path which is closest to the center of the voxel, and its distance
                t = u * du + v * dv - start
                e = p - (v * du - u * dv)
                dx, dy = c * du - s * dv, s * du + c * dv
                parallel_x, parallel_y = dr.abs(dx) < PARALLEL, dr.abs(dy) < PARALLEL
                e -= dr.select(parallel_x, grid.shift * dy, 0.)
                e += dr.select(parallel_y, grid.shift * dx, 0.)
                # The large numbers only decide whether the ray hits the voxel
                inv_x = dr.rcp(dr.select(parallel_x, 1e-10, dx))
                inv_y = dr.rcp(dr.select(parallel_y, 1e-10, dy))
                center_x, center_y = e * dy * inv_x, -e * dx * inv_y
                width_x, width_y = half_x * dr.abs(inv_x), half_y * dr.abs(inv_y)
                t0 = dr.maximum(t + dr.maximum(center_x - width_x, center_y - width_y), 0.)
                t1 = dr.minimum(t + dr.minimum(center_x + width_x, center_y + width_y), length)

                hit = t0 < t1
                weight = dr.select(hit, _absorbed(sigma_t, attenuation, t0, t1), 0.)
                dose += weight * dr.gather(mi.ArrayXf, patterns, row + dr.reinterpret_array(mi.UInt32, column), hit,
                                           shape=(PACKET_TABLE, dr.width(idx)))
                i += 1
            pattern += 1

        volume = dr.zeros(mi.Float, PACKET_TABLE * dr.width(idx))
        dr.scatter(volume, dose, idx)
        dr.eval(volume)
        return volume


def _absorbed(sigma_t, attenuation, t0, t1):
    """`attenuation * (exp(-sigma_t * t0) - exp(-sigma_t * t1))` without cancellation. It is zero if `t0 > t1`."""
    half = 0.5 * sigma_t * dr.maximum(t1 - t0, 0.)
    return 2. * attenuation * dr.exp(-dr.fma(sigma_t, t0, half)) * dr.sinh(half)


def _is_extruded(shape):
    """Whether a mesh has the same cross section for all z. Top and bottom are allowed."""
    faces = shape.face_indices(dr.arange(mi.UInt32, shape.face_count()))
    a, b, c = [shape.vertex_position(faces[i]).numpy().astype(np.float64) for i in range(3)]
    normal = np.cross(b - a, c - a, axis=0)
    area = np.linalg.norm(normal, axis=0)
    slope = np.abs(normal[2]) / np.where(area > 0, area, 1)
    zmin, zmax = _to_list(shape.bbox().min)[2], _to_list(shape.bbox().max)[2]
    tol = 1e-5 * (zmax - zmin)
    z = np.concatenate([a[2], b[2], c[2]])
    return bool(np.all((slope < 1e-5) | (slope > 1 - 1e-5)) and np.all((z < zmin + tol) | (z > zmax - tol)))


def fast_mode_issues(scene: mi.Scene, sensor: mi.Sensor, integrator: VolumeIntegrator) -> List[str]:
    """
    Returns everything which is not compatible with `fastvolumeintegrator`. The list is empty if it can be used. `integrator`
    provides the settings, it can also be a `volumeintegrator`.
    """
    # The modules are reloaded if the variant changes
    from ..projector import CollimatedProjector
    from ..motion import CircularMotion
    from ..sensor import DDAVolumetricSensor

    issues = []
    if not integrator.regular_sampling:
        issues.append("'regular_sampling' = false")
    if not integrator.transmission_only:
        issues.append("'transmission_only' = false")
    if integrator.sample_time:
        issues.append("'sample_time' = true")

    if len(scene.emitters()) != 1:
        issues.append(f"{len(scene.emitters())} projectors, there has to be exactly one")
    for projector in scene.emitters():
        if type(projector) is not CollimatedProjector:
            issues.append(f"a projector of the type {type(projector).__name__}, it has to be 'collimated'")
        elif type(projector.motion) is not CircularMotion:
            issues.append("a motion of the projector which is not 'circular'")

    is_dda = type(sensor) is DDAVolumetricSensor
    if not is_dda:
        issues.append(f"a sensor of the type {type(sensor).__name__}, it has to be 'dda'")
    if sensor.film().surface_aware:
        issues.append("a surface-aware sensor")

    medium, target_shape = integrator.parse_scene(scene)
    if not medium.is_homogeneous():
        issues.append("an inhomogeneous medium")
    elif dr.any(medium.get_scattering_coefficients(mi.MediumInteraction3f())[0] != 0, axis=None):
        issues.append("a scattering medium, the 'albedo' has to be 0")

    grid = _Grid(sensor) if is_dda else None
    lower = []
    for shape in scene.shapes():
        if target_shape is not None and dr.all(mi.ShapePtr(shape) == target_shape):
            # It has no influence on the light
            continue
        if mi.has_flag(shape.bsdf().flags(), mi.BSDFFlags.Smooth):
            issues.append(f"the material of '{shape.id()}', it has to be transparent (the fast mode does not calculate shadows)")
            continue

        if shape.shape_type() == mi.ShapeType.Cylinder.value:
            to_world = np.array(mi.traverse(shape)['to_world'].matrix.numpy()).reshape(4, 4, -1)[..., 0]
            off_axis = np.abs(np.concatenate([to_world[2, :2], to_world[:2, 2]]))
            extruded = np.all(off_axis <= 1e-6 * np.abs(to_world[:3, :3]).max())
        else:
            extruded = shape.is_mesh() and _is_extruded(shape)
        if not extruded:
            issues.append(f"the shape of '{shape.id()}', its cross section has to be the same for all z (e.g. a vertical cylinder, but not a sphere)")
        elif is_dda and (_to_list(shape.bbox().min)[2] > grid.zmin or _to_list(shape.bbox().max)[2] < grid.zmax):
            lower.append(f"'{shape.id()}'")
    if lower:
        issues.append(f"a sensor which is higher than {', '.join(lower)}")

    return issues


class FastVolumeIntegrator(VolumeIntegrator):
    """
    Same result as `VolumeIntegrator`, but more than ten times faster. Only for collimated projectors, vials with the same
    cross section for all z and no scattering, see `fast_mode_issues`. One ray per pixel is used, so `spp` is ignored.

    With `split_rows`, the light of a pixel is distributed to all slices which it overlaps. Otherwise, it belongs to the slice at
    the center of the pixel.
    """
    def __init__(self, props):
        super().__init__(props)
        self.regular_sampling = props.get('regular_sampling', True)
        self.split_rows = props.get('split_rows', False)
        # The paths have to be deterministic
        self.rr_depth = 2**30
        self._checked = None
        self.clear_cache()

    def to_string(self):
        return ('FastVolumeIntegrator[\n'
                f'    {self.print_time=},\n'
                f'    {self.max_depth=},\n'
                f'    {self.split_rows=},\n'
                ']')

    def clear_cache(self):
        """Free the memory of the table and the sparse matrix"""
        self._table_key = self._table = None
        self._matrix_key = self._matrix = None

    def render(self, scene, sensor=0, seed=0, spp=0, develop=True, evaluate=True):
        with dr.suspend_grad():
            sensor, projector = self._setup(scene, sensor)
            return self._primal(scene, sensor, projector, dr.detach(projector.active_data))

    def render_forward(self, scene, params, sensor=0, seed=0, spp=0):
        self._check_gradients(params)
        sensor, projector = self._setup(scene, sensor)
        # The dose is a linear function of the patterns
        tangent = dr.grad(projector.active_data)
        with dr.suspend_grad():
            return self._primal(scene, sensor, projector, tangent)

    def render_backward(self, scene, params, grad_in, sensor=0, seed=0, spp=0):
        self._check_gradients(params)
        sensor, projector = self._setup(scene, sensor)
        with dr.suspend_grad():
            grad = self._backward(scene, sensor, projector, grad_in)
        if dr.grad_enabled(projector.active_data):
            dr.backward_from(projector.active_data * grad, dr.ADFlag.ClearInterior | dr.ADFlag.AllowNoGrad)

    def find_pixels(self, scene, sensor, volume, block_size=2**27):
        """
        Returns the active pixels of the projector whose light reaches a voxel in which `volume` is larger than 0. All other
        pixels are not useful to print this volume.
        """
        sensor, projector = self._setup(scene, sensor)
        pixels, data = projector.active_pixels, projector.active_data
        size, found = dr.width(pixels), []
        try:
            with dr.suspend_grad():
                # Limit the memory for large projectors
                for first in range(0, size, block_size):
                    n = min(block_size, size - first)
                    block = dr.gather(mi.UInt32, pixels, dr.arange(mi.UInt32, n) + first)
                    dr.eval(block)
                    projector.active_pixels, projector.active_data = block, dr.zeros(mi.Float, n)
                    selected = dr.compress(self._backward(scene, sensor, projector, volume) > 0)
                    if dr.width(selected) > 0:
                        found.append(dr.gather(mi.UInt32, block, selected))
                        dr.eval(found[-1])
        finally:
            projector.active_pixels, projector.active_data = pixels, data
        return dr.concat(found) if found else mi.UInt32()

    def _setup(self, scene, sensor):
        if isinstance(sensor, int):
            sensor = scene.sensors()[sensor]
        # Only checked once, because the type of the scene does usually not change
        if self._checked is None or self._checked[0] is not scene or self._checked[1] is not sensor:
            issues = fast_mode_issues(scene, sensor, self)
            if issues:
                raise ValueError(f"[{self.__class__.__name__}] Not compatible with {'; '.join(issues)}. "
                                 "Please use 'volumeintegrator'.")
            self._checked = (scene, sensor)
        sensor.film().clear()
        return sensor, scene.emitters()[0]

    def _check_gradients(self, params):
        others = [key for key, value in params if dr.grad_enabled(value) and not key.endswith('active_data')]
        if others:
            raise ValueError(f"[{self.__class__.__name__}] Only gradients with respect to the patterns are supported, but not "
                             f"for {others}. Please use 'volumeintegrator'.")

    def _sigma_t(self, scene):
        medium, _ = self.parse_scene(scene)
        return dr.opaque(mi.Float, medium.get_scattering_coefficients(mi.MediumInteraction3f())[2][0][0])

    def _row_slices(self, grid, projector):
        """
        Returns a list of slices and weights for all rows of the patterns. The slice is INVALID if there is not any. The length
        of the list is the maximum number of slices per row. Also returns the row which is closest to the center.
        """
        _, h, w = projector.size()
        position = mi.Vector2f(0.5 / w, (dr.arange(mi.Float, h) + 0.5) / h)
        ray, _ = projector.sample_ray(mi.Float(0.), mi.Vector2f(0.), position, mi.Point2f(0.))
        z = ray.o.z.numpy().astype(np.float64)
        center_row = int(np.argmin(np.abs(z - 0.5 * (grid.zmin + grid.zmax))))
        # In units of slices
        z = (z - grid.zmin) / grid.voxel_size_z
        if self.split_rows:
            height = _to_list(projector.pixel_size)[1] / grid.voxel_size_z
            first = np.floor(z - 0.5 * height).astype(np.int64)
            slices = first + np.arange(int(np.ceil(height)) + 1)[:, None]
            overlap = np.minimum(z + 0.5 * height, slices + 1) - np.maximum(z - 0.5 * height, slices)
            weights = np.maximum(overlap / height, 0)
            # Ignore rounding errors, such that there is only one slice per row if the pixels fit to the slices
            weights[weights < 1e-4] = 0
            weights /= weights.sum(axis=0)
        else:
            slices, weights = np.floor(z).astype(np.int64)[None], np.ones((1, h))
        weights[(slices < 0) | (slices >= grid.res.z)] = 0
        # Move the slices without light to the end
        order = np.argsort(weights == 0, axis=0, kind='stable')
        slices, weights = np.take_along_axis(slices, order, axis=0), np.take_along_axis(weights, order, axis=0)
        slices[weights == 0] = INVALID
        count = max(1, int(np.any(weights > 0, axis=1).sum()))
        return [(mi.UInt32(slices[i].astype(np.uint32)), mi.Float(weights[i].astype(np.float32)))
                for i in range(count)], center_row

    def _trace(self, scene, projector, center_row, max_segments=1):
        """Trace one row of rays per pattern through the scene"""
        n, h, w = projector.size()
        idx = dr.arange(mi.UInt32, n * w)
        pattern = idx // w
        position = mi.Vector2f((mi.Float(idx - pattern * w) + 0.5) / w, (center_row + 0.5) / h)
        ray, _ = projector.sample_ray(mi.Float(pattern) / n, mi.Vector2f(0.), position, mi.Point2f(0.))

        recorder = _PathRecorder(n * w, max_segments)
        # The paths are deterministic, but `sample` requires a sampler
        sampler = mi.load_dict({'type': 'independent'})
        sampler.seed(0, n * w)
        self.sample(mode=dr.ADMode.Primal, scene=scene, sampler=sampler, ray=ray, Le=mi.Spectrum(1.), sensor=recorder,
                    depth=mi.UInt32(0), δL=None, active=mi.Bool(True))
        dr.eval(recorder.count, recorder.origin, recorder.direction, recorder.length, recorder.attenuation)

        n_segments = dr.max(recorder.count)[0]
        if n_segments > max_segments:
            return self._trace(scene, projector, center_row, n_segments)
        return recorder

    def _trace_table(self, scene, projector, grid, center_row):
        """Same as `_trace`, but also returns the table, or `None` if the vial is not round"""
        recorder = self._trace(scene, projector, center_row)
        n, h, w = projector.size()
        ray, _ = projector.sample_ray(dr.arange(mi.Float, n) / n, mi.Vector2f(0.), mi.Vector2f(0.5), mi.Point2f(0.))
        arrays = [*recorder.arrays(), ray.d.x, ray.d.y]
        if self._table_key is None or self._table_key[0] != grid.key() or not _is_same(self._table_key[1], arrays):
            table = _RayTable.create(recorder, ray.d.numpy()[:2].astype(np.float64), grid)
            self._table = table if table is not None and table.valid else None
            self._table_key = (grid.key(), arrays)
        return (recorder, None) if self._table is None else (self._table.recorder, self._table)

    def _paths(self, projector, grid, row_slices, recorder):
        """All paths which contribute to the volume, or `None` if there are not any"""
        n, h, w = projector.size()
        idx = dr.arange(mi.UInt32, recorder.n_rays * recorder.max_segments)
        segment = idx // recorder.n_rays
        ray = idx - segment * recorder.n_rays

        parallel = dr.abs(recorder.direction) < PARALLEL
        direction = mi.Vector2f(dr.select(parallel, 0., recorder.direction))
        origin = mi.Point2f(recorder.origin + dr.select(parallel, grid.shift, 0.))
        start, end = self._clip(grid, origin, direction, recorder.length)
        valid = (segment < dr.gather(mi.UInt32, recorder.count, ray)) & (recorder.attenuation > 0) & (start < end)
        if projector.active_size() < n * h * w:
            # Ignore the rays without any active pixel
            pixel_ray, pixel_row = self._pixels(projector)
            used = dr.zeros(mi.Bool, n * w)
            for slices, _ in row_slices:
                dr.scatter(used, mi.Bool(True), pixel_ray, dr.gather(mi.UInt32, slices, pixel_row) != INVALID)
            valid &= dr.gather(mi.Bool, used, ray)
        selected = dr.compress(valid)
        if dr.width(selected) == 0:
            return None

        ray = dr.gather(mi.UInt32, ray, selected)
        hit = dr.zeros(mi.UInt32, n * w)
        dr.scatter(hit, mi.UInt32(1), ray)
        dr.eval(hit)
        row = dr.prefix_sum(hit)
        n_rows = int(dr.sum(hit)[0])
        ray_row = dr.select(hit > 0, row, INVALID)

        gather = lambda array: dr.gather(type(array), array, selected)
        paths = _Paths(gather(origin), gather(direction), gather(recorder.length),
                       gather(recorder.attenuation), dr.gather(mi.UInt32, ray_row, ray), ray // w, ray_row, n_rows)
        dr.eval(paths.arrays(), paths.ray_row)
        return paths

    def _pixels(self, projector):
        """Ray and row of all active pixels"""
        _, h, w = projector.size()
        pixel_row = projector.active_pixels // w
        column = projector.active_pixels - pixel_row * w
        pattern = pixel_row // h
        return pattern * w + column, pixel_row - pattern * h

    def _packed_index(self, projector, row_slices, paths, first, last, size=PACKET):
        """
        For each entry of `row_slices`, yield the index of the active pixels in the packed patterns, whether they are required
        for the packets `first:last`, which consist of `size` slices, and their weight. If `paths` is `None`, the packed patterns
        contain all rays.
        """
        n_rows = projector.size()[0] * projector.size()[2]
        for slices, weights in row_slices:
            row, pattern_row = self._pixels(projector)
            slices = dr.gather(mi.UInt32, slices, pattern_row)
            if paths is not None:
                row, n_rows = dr.gather(mi.UInt32, paths.ray_row, row), paths.n_rows
            valid = (slices != INVALID) & (row != INVALID) & (slices >= first * size) & (slices < last * size)
            slices -= first * size
            packet = slices // size
            yield (packet * n_rows + row) * size + slices - packet * size, valid, dr.gather(mi.Float, weights, pattern_row)

    def _pack(self, projector, row_slices, paths, first, last, data, size=PACKET):
        """The packed patterns, i.e. the light for each slice"""
        n_rows = projector.size()[0] * projector.size()[2] if paths is None else paths.n_rows
        patterns = dr.zeros(mi.Float, (last - first) * n_rows * size)
        # More than one row of a pattern can hit the same slice
        for idx, valid, weight in self._packed_index(projector, row_slices, paths, first, last, size):
            dr.scatter_add(patterns, data * weight, idx, valid)
        dr.eval(patterns)
        return patterns

    def _batches(self, sensor, grid, n_rows, packet=PACKET):
        """Split the packets, to limit the size of the packed arrays"""
        n_packets = (sensor.resolution().z + packet - 1) // packet
        size = max(1, MAX_BLOCK_SIZE // (4 * packet * max(grid.size, n_rows)))
        return [(first, min(first + size, n_packets)) for first in range(0, n_packets, size)]

    def _scale(self, sensor, projector):
        # Power of a pixel per volume of a voxel
        return self.print_time * np.prod(_to_list(projector.pixel_size)) / np.prod(_to_list(sensor.voxel_size))

    def _clip(self, grid, origin, direction, length):
        """Part of the path within the grid"""
        a = (grid.min - origin) / direction
        b = (grid.min + grid.voxel_size * mi.ScalarVector2f(grid.res.x, grid.res.y) - origin) / direction
        return dr.maximum(dr.max(dr.minimum(a, b)), 0.), dr.minimum(dr.min(dr.maximum(a, b)), length)

    @dr.syntax
    def _march(self, grid, paths, idx, sigma_t, active, state, visit):
        """
        Follow the paths `idx` through the grid. For each voxel, `state = visit(state, x, y, weight, active)` is called, where
        `weight` is the fraction of the light which is absorbed in the voxel.
        """
        origin = dr.gather(mi.Point2f, paths.origin, idx)
        direction = dr.gather(mi.Vector2f, paths.direction, idx)
        attenuation = dr.gather(mi.Float, paths.attenuation, idx)
        t, end = self._clip(grid, origin, direction, dr.gather(mi.Float, paths.length, idx))

        active = mi.Bool(active) & (t < end)
        size = mi.ScalarVector2i(grid.res.x, grid.res.y)
        voxel = mi.Vector2i(dr.clip(mi.Vector2i((origin + t * direction - grid.min) / grid.voxel_size), 0, size - 1))
        forward = direction > 0
        # Distance to the next grid line is `offset + voxel * slope`. This does not accumulate rounding errors.
        valid = direction != 0
        inv = dr.rcp(direction)
        slope = dr.select(valid, grid.voxel_size * inv, 0.)
        offset = dr.select(valid, (grid.min + dr.select(forward, grid.voxel_size, 0.) - origin) * inv, dr.inf)

        while dr.hint(active, label="March"):
            line = dr.fma(mi.Vector2f(voxel), slope, offset)
            # Never go back due to rounding errors
            t_next = dr.maximum(dr.minimum(dr.min(line), end), t)
            weight = _absorbed(sigma_t, attenuation, t, t_next)
            state = visit(state, mi.UInt32(voxel.x), mi.UInt32(voxel.y), weight, active)

            t = t_next
            step_x = line.x <= line.y
            voxel.x += dr.select(step_x, dr.select(forward.x, 1, -1), 0)
            voxel.y += dr.select(step_x, 0, dr.select(forward.y, 1, -1))
            active &= (t < end) & dr.all(voxel >= 0) & dr.all(voxel < size)

        return state

    def _angle_blocks(self, n_patterns, grid, paths):
        """Ranges of patterns, such that their matrices do not exceed the memory limit. Returns also the total size."""
        # A path crosses at most `res.x + res.y` voxels, but around 2/3 of it on average
        size = 8 * paths.size * (grid.res.x + grid.res.y) * 2 // 3
        counters = 4 * n_patterns * grid.size
        blocks = min(n_patterns, max(1, -(-max(size, counters) // MAX_BLOCK_SIZE)))
        edges = [i * n_patterns // blocks for i in range(blocks + 1)]
        return list(zip(edges[:-1], edges[1:])), size

    def _build_matrix(self, grid, paths, sigma_t, first, last):
        """
        Sparse matrix for the patterns `first:last`. The entries of a voxel are sorted by the angle. Therefore, neighbouring
        voxels access the same part of the patterns at the same time.
        """
        n = last - first
        idx = dr.arange(mi.UInt32, paths.size)
        angle = paths.pattern - first
        active = (paths.pattern >= first) & (paths.pattern < last)

        # How many rays of each pattern cross a voxel?
        count = dr.zeros(mi.UInt32, grid.size * n)
        def increase(state, x, y, weight, active):
            dr.scatter_add(count, mi.UInt32(1), grid.index(x, y) * n + angle, active)
            return state
        self._march(grid, paths, idx, sigma_t, active, mi.UInt32(0), increase)
        dr.eval(count)

        position = dr.block_prefix_sum(count, n)
        length = dr.block_sum(count, n)
        dr.eval(position, length)
        del count
        # Each voxel of a tile has the same number of entries, including the padding
        tile_length = dr.block_reduce(dr.ReduceOp.Max, length, TILE)
        tile_start = dr.prefix_sum(tile_length) * TILE
        dr.eval(tile_length, tile_start)
        size = int(tile_start[-1] + tile_length[-1] * TILE)

        # Pairs of the weight and the row of the packed patterns
        entries = dr.zeros(mi.UInt32, 2 * max(size, 1))
        def insert(state, x, y, weight, active):
            voxel = grid.index(x, y)
            k = dr.scatter_inc(position, voxel * n + angle, active)
            i = dr.gather(mi.UInt32, tile_start, voxel // TILE, active) + k * TILE + voxel % TILE
            dr.scatter(entries, mi.Vector2u(dr.reinterpret_array(mi.UInt32, weight), paths.row), i, active)
            return state
        self._march(grid, paths, idx, sigma_t, active, mi.UInt32(0), insert)
        dr.eval(entries)
        return tile_start, length, entries

    def _matrices(self, projector, grid, paths, sigma_t):
        """The sparse matrices for all blocks of patterns"""
        key = (float(sigma_t[0]), grid.key())
        if self._matrix is not None and self._matrix_key[0] == key and paths.n_rows == self._matrix_key[1].n_rows and \
                _is_same(paths.arrays(), self._matrix_key[1].arrays()):
            return self._matrix
        self.clear_cache()

        blocks, size = self._angle_blocks(projector.size()[0], grid, paths)
        build = lambda block: self._build_matrix(grid, paths, sigma_t, *block)
        if size > MAX_MATRIX_SIZE:
            return map(build, blocks)
        self._matrix = [build(block) for block in blocks]
        self._matrix_key = (key, paths)
        return self._matrix

    @dr.syntax
    def _multiply(self, grid, matrix, patterns, n_rows, volume, n_packets):
        """Add the product of the matrix and the packed patterns to the packed volume"""
        tile_start, length, entries = matrix
        idx = dr.arange(mi.UInt32, n_packets * grid.size)
        packet = idx // grid.size
        voxel = idx - packet * grid.size

        i = dr.gather(mi.UInt32, tile_start, voxel // TILE) + voxel % TILE
        end = i + dr.gather(mi.UInt32, length, voxel) * TILE
        dose = dr.zeros(mi.ArrayXf, (PACKET, dr.width(idx)))
        while dr.hint(i < end, label="Sparse matrix"):
            entry = dr.gather(mi.Vector2u, entries, i)
            dose += dr.reinterpret_array(mi.Float, entry.x) * \
                dr.gather(mi.ArrayXf, patterns, packet * n_rows + entry.y, shape=(PACKET, dr.width(idx)))
            i += TILE

        dr.scatter_add(volume, dose, idx, mode=dr.ReduceMode.NoConflicts)
        dr.eval(volume)

    def _primal(self, scene, sensor, projector, data):
        res = sensor.resolution()
        grid = _Grid(sensor)
        sigma_t = self._sigma_t(scene)
        row_slices, center_row = self._row_slices(grid, projector)
        recorder, table = self._trace_table(scene, projector, grid, center_row)
        paths = self._paths(projector, grid, row_slices, recorder)
        result = dr.zeros(mi.TensorXf, (res.z, res.y, res.x, 1))
        data = data * self._scale(sensor, projector)

        if paths is not None and table is not None:
            for first, last in self._batches(sensor, grid, projector.size()[0] * projector.size()[2], PACKET_TABLE):
                patterns = self._pack(projector, row_slices, None, first, last, data, PACKET_TABLE)
                volume = table.backproject(grid, patterns, last - first, sigma_t)
                idx, voxel = self._packed_voxels(res, grid, first, last, PACKET_TABLE)
                dr.scatter(result.array, dr.gather(mi.Float, volume, idx), voxel)
                dr.eval(result)
        elif paths is not None:
            batches = self._batches(sensor, grid, paths.n_rows)
            packed = [dr.zeros(mi.Float, (last - first) * grid.size * PACKET) for first, last in batches]
            patterns = [None] * len(batches)
            for matrix in self._matrices(projector, grid, paths, sigma_t):
                for i, (first, last) in enumerate(batches):
                    if patterns[i] is None:
                        patterns[i] = self._pack(projector, row_slices, paths, first, last, data)
                    self._multiply(grid, matrix, patterns[i], paths.n_rows, packed[i], last - first)
                    if len(batches) > 1:
                        patterns[i] = None

            for (first, last), volume in zip(batches, packed):
                idx, voxel = self._packed_voxels(res, grid, first, last)
                dr.scatter(result.array, dr.gather(mi.Float, volume, idx), voxel)
            dr.eval(result)

        sensor.film().data = result
        return result

    def _packed_voxels(self, res, grid, first, last, size=PACKET):
        """Index in the packed volume and in the volume, for all voxels of the packets `first:last` with `size` slices"""
        first_slice, last_slice = first * size, min(last * size, res.z)
        i = dr.arange(mi.UInt32, (last_slice - first_slice) * res.y * res.x)
        yz = i // res.x
        x = i - yz * res.x
        z = yz // res.y
        y = yz - z * res.y
        packet = z // size
        return (packet * grid.size + grid.index(x, y)) * size + z - packet * size, i + first_slice * res.y * res.x

    def _backward(self, scene, sensor, projector, grad_in):
        res = sensor.resolution()
        grid = _Grid(sensor)
        sigma_t = self._sigma_t(scene)
        row_slices, center_row = self._row_slices(grid, projector)
        recorder, _ = self._trace_table(scene, projector, grid, center_row)
        paths = self._paths(projector, grid, row_slices, recorder)
        result = dr.zeros(mi.Float, projector.active_size())
        if paths is None:
            return result
        # If only a part of the pixels is active, skip the packets without any of them
        sparse = projector.active_size() < np.prod(projector.size())

        for first, last in self._batches(sensor, grid, paths.n_rows):
            volume = dr.zeros(mi.Float, (last - first) * grid.size * PACKET)
            idx, voxel = self._packed_voxels(res, grid, first, last)
            dr.scatter(volume, dr.gather(mi.Float, grad_in.array, voxel), idx)
            pixels = list(self._packed_index(projector, row_slices, paths, first, last))
            used = None
            if sparse:
                used = dr.zeros(mi.Bool, (last - first) * paths.n_rows)
                for pixel_idx, valid, _ in pixels:
                    dr.scatter(used, mi.Bool(True), pixel_idx // PACKET, valid)
            dr.eval(volume, used)

            n = (last - first) * paths.size
            idx = dr.arange(mi.UInt32, n)
            packet = idx // paths.size
            path = idx - packet * paths.size
            row = packet * paths.n_rows + dr.gather(mi.UInt32, paths.row, path)
            active = dr.gather(mi.Bool, used, row) if sparse else mi.Bool(True)
            def add(state, x, y, weight, active):
                return state + weight * dr.gather(mi.ArrayXf, volume, packet * grid.size + grid.index(x, y), active,
                                                  shape=(PACKET, n))
            grad = self._march(grid, paths, path, sigma_t, active, dr.zeros(mi.ArrayXf, (PACKET, n)), add)

            packed = dr.zeros(mi.Float, (last - first) * paths.n_rows * PACKET)
            if paths.size == paths.n_rows:
                dr.scatter(packed, grad, row)
            else:
                dr.scatter_add(packed, grad, row)
            dr.eval(packed)
            for pixel_idx, valid, weight in pixels:
                result += weight * dr.gather(mi.Float, packed, pixel_idx, valid)
            dr.eval(result)

        return result * self._scale(sensor, projector)

mi.register_integrator("fastvolumeintegrator", FastVolumeIntegrator)
