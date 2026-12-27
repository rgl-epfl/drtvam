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
#     general integrator. Instead, each voxel sums up the rays which cross it. Those rays and their weights are stored in a
#     sparse matrix. It is small, because it is the same for all the slices.
#
# Both use identical weights, so they are the exact transpose of each other.

# Number of slices which are processed together. A power of two, such that Dr.Jit can use packet memory operations
PACKET = 8
# The voxels are sorted in tiles of 8 x 4 voxels, and a tile is processed by one warp of the GPU.
# The k-th matrix entries of all voxels of a tile are contiguous in memory.
TILE = 32
# Pixels or rays which are not used
INVALID = 0xffffffff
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


def _to_list(vector):
    return [float(x) for x in np.array(vector).ravel()]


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
        # Including the padding of the tiles
        self.size = self.n_tiles * TILE

    def index(self, x, y):
        return (((y >> 2) * self.tiles_x + (x >> 3)) << 5) + ((y & 3) << 3) + (x & 7)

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

    def is_same(self, other):
        a, b = self.arrays(), other.arrays()
        if self.size != other.size or self.n_rows != other.n_rows or any(type(x) != type(y) for x, y in zip(a, b)):
            return False
        equal = mi.Bool(True)
        for x, y in zip(a, b):
            equal &= (x == y)
        return dr.all(equal)[0]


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


def fast_mode_issue(scene: mi.Scene, sensor: mi.Sensor, integrator: VolumeIntegrator) -> Optional[str]:
    """
    Returns why `fastvolumeintegrator` cannot be used for the scene, or `None` if it can be used. `integrator` provides the
    settings, it can also be a `volumeintegrator`.
    """
    # The modules are reloaded if the variant changes
    from ..projector import CollimatedProjector
    from ..motion import CircularMotion
    from ..sensor import DDAVolumetricSensor

    if not integrator.regular_sampling:
        return "'regular_sampling' is disabled"
    if not integrator.transmission_only:
        return "'transmission_only' is disabled"
    if integrator.sample_time:
        return "'sample_time' is enabled"

    if len(scene.emitters()) != 1:
        return "the scene needs exactly one projector"
    projector = scene.emitters()[0]
    if type(projector) is not CollimatedProjector:
        return "the projector is not collimated"
    if type(projector.motion) is not CircularMotion:
        return "the motion of the projector is not circular"

    if type(sensor) is not DDAVolumetricSensor:
        return "the type of the sensor is not 'dda'"
    if sensor.film().surface_aware:
        return "the film is surface aware"

    medium, target_shape = integrator.parse_scene(scene)
    if not medium.is_homogeneous():
        return "the medium is not homogeneous"
    sigma_s, _, sigma_t = medium.get_scattering_coefficients(mi.MediumInteraction3f())
    if dr.any(dr.any(sigma_s != 0)):
        return "the medium is scattering"

    grid = _Grid(sensor)
    for shape in scene.shapes():
        flags = shape.bsdf().flags()
        if mi.has_flag(flags, mi.BSDFFlags.Smooth):
            return f"the material of '{shape.id()}' is neither clear nor index matched"
        if target_shape is not None and dr.all(mi.ShapePtr(shape) == target_shape):
            # It has no influence on the light
            continue

        if shape.shape_type() == mi.ShapeType.Cylinder.value:
            to_world = np.array(mi.traverse(shape)['to_world'].matrix.numpy()).reshape(4, 4, -1)[..., 0]
            off_axis = np.abs(np.concatenate([to_world[2, :2], to_world[:2, 2]]))
            extruded = np.all(off_axis <= 1e-6 * np.abs(to_world[:3, :3]).max())
        else:
            extruded = shape.is_mesh() and _is_extruded(shape)
        if not extruded:
            return f"the cross section of '{shape.id()}' changes along z"
        if _to_list(shape.bbox().min)[2] > grid.zmin or _to_list(shape.bbox().max)[2] < grid.zmax:
            return f"the sensor is higher than '{shape.id()}'"

    return None


class FastVolumeIntegrator(VolumeIntegrator):
    """
    Same result as `VolumeIntegrator`, but more than ten times faster. Only for collimated projectors, vials with the same
    cross section for all z and no scattering, see `fast_mode_issue`. One ray per pixel is used, so `spp` is ignored.
    """
    def __init__(self, props):
        super().__init__(props)
        self.regular_sampling = props.get('regular_sampling', True)
        # The paths have to be deterministic
        self.rr_depth = 2**30
        self._checked = None
        self._matrix_key = None
        self._matrix = None

    def to_string(self):
        return ('FastVolumeIntegrator[\n'
                f'    {self.print_time=},\n'
                f'    {self.max_depth=},\n'
                ']')

    def clear_cache(self):
        """Free the memory of the sparse matrix"""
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

    def _setup(self, scene, sensor):
        if isinstance(sensor, int):
            sensor = scene.sensors()[sensor]
        # Only checked once, because the type of the scene does usually not change
        if self._checked is None or self._checked[0] is not scene or self._checked[1] is not sensor:
            issue = fast_mode_issue(scene, sensor, self)
            if issue is not None:
                raise ValueError(f"[{self.__class__.__name__}] Not possible because {issue}. Please use 'volumeintegrator'.")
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
        """Slice of the volume for each row of the patterns, or INVALID. Also returns the row which is closest to the center."""
        _, h, w = projector.size()
        position = mi.Vector2f(0.5 / w, (dr.arange(mi.Float, h) + 0.5) / h)
        ray, _ = projector.sample_ray(mi.Float(0.), mi.Vector2f(0.), position, mi.Point2f(0.))
        z = ray.o.z
        inside = (z > grid.zmin) & (z < grid.zmax)
        slices = mi.UInt32(dr.clip(mi.Int32((z - grid.zmin) / grid.voxel_size_z), 0, grid.res.z - 1))
        slices = dr.select(inside, slices, INVALID)
        dr.eval(slices)
        return slices, int(np.argmin(np.abs(z.numpy() - 0.5 * (grid.zmin + grid.zmax))))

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

    def _paths(self, scene, projector, grid, row_slices, center_row):
        """All paths which contribute to the volume, or `None` if there are not any"""
        n, h, w = projector.size()
        recorder = self._trace(scene, projector, center_row)
        idx = dr.arange(mi.UInt32, recorder.n_rays * recorder.max_segments)
        segment = idx // recorder.n_rays
        ray = idx - segment * recorder.n_rays

        start, end = self._clip(grid, recorder.origin, recorder.direction, recorder.length)
        valid = (segment < dr.gather(mi.UInt32, recorder.count, ray)) & (recorder.attenuation > 0) & (start < end)
        if projector.active_size() < n * h * w:
            # Ignore the rays without any active pixel
            pixel_ray, pixel_slice = self._pixels(projector, row_slices)
            used = dr.zeros(mi.Bool, n * w)
            dr.scatter(used, mi.Bool(True), pixel_ray, pixel_slice != INVALID)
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
        paths = _Paths(gather(recorder.origin), gather(recorder.direction), gather(recorder.length),
                       gather(recorder.attenuation), dr.gather(mi.UInt32, ray_row, ray), ray // w, ray_row, n_rows)
        dr.eval(paths.arrays(), paths.ray_row)
        return paths

    def _pixels(self, projector, row_slices):
        """Ray and slice of all active pixels"""
        _, h, w = projector.size()
        pixel_row = projector.active_pixels // w
        column = projector.active_pixels - pixel_row * w
        pattern = pixel_row // h
        return pattern * w + column, dr.gather(mi.UInt32, row_slices, pixel_row - pattern * h)

    def _packed_index(self, projector, row_slices, paths, first, last):
        """Index of the active pixels in the packed patterns, and whether they are required for the packets `first:last`"""
        ray, slices = self._pixels(projector, row_slices)
        row = dr.gather(mi.UInt32, paths.ray_row, ray)
        valid = (slices != INVALID) & (row != INVALID) & (slices >= first * PACKET) & (slices < last * PACKET)
        slices -= first * PACKET
        packet = slices // PACKET
        return (packet * paths.n_rows + row) * PACKET + slices - packet * PACKET, valid

    def _batches(self, sensor, grid, paths):
        """Split the packets, to limit the size of the packed arrays"""
        n_packets = (sensor.resolution().z + PACKET - 1) // PACKET
        size = max(1, MAX_BLOCK_SIZE // (4 * PACKET * max(grid.size, paths.n_rows)))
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
        valid = dr.abs(direction) > 1e-8
        inv = dr.rcp(direction)
        slope = dr.select(valid, grid.voxel_size * inv, 0.)
        offset = dr.select(valid, (grid.min + dr.select(forward, grid.voxel_size, 0.) - origin) * inv, dr.inf)

        while dr.hint(active, label="March"):
            line = dr.fma(mi.Vector2f(voxel), slope, offset)
            t_next = dr.minimum(dr.min(line), end)
            # exp(-sigma_t * t) - exp(-sigma_t * t_next), without cancellation
            half = 0.5 * sigma_t * dr.maximum(t_next - t, 0.)
            weight = 2. * attenuation * dr.exp(-dr.fma(sigma_t, t, half)) * dr.sinh(half)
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
        if self._matrix is not None and self._matrix_key[0] == key and paths.is_same(self._matrix_key[1]):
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
        paths = self._paths(scene, projector, grid, row_slices, center_row)
        result = dr.zeros(mi.TensorXf, (res.z, res.y, res.x, 1))

        if paths is not None:
            batches = self._batches(sensor, grid, paths)
            packed = [dr.zeros(mi.Float, (last - first) * grid.size * PACKET) for first, last in batches]
            data = data * self._scale(sensor, projector)
            patterns = [None] * len(batches)
            for matrix in self._matrices(projector, grid, paths, sigma_t):
                for i, (first, last) in enumerate(batches):
                    if patterns[i] is None:
                        idx, valid = self._packed_index(projector, row_slices, paths, first, last)
                        patterns[i] = dr.zeros(mi.Float, (last - first) * paths.n_rows * PACKET)
                        # More than one row of a pattern can hit the same slice
                        dr.scatter_add(patterns[i], data, idx, valid)
                        dr.eval(patterns[i])
                    self._multiply(grid, matrix, patterns[i], paths.n_rows, packed[i], last - first)
                    if len(batches) > 1:
                        patterns[i] = None

            for (first, last), volume in zip(batches, packed):
                idx, voxel = self._packed_voxels(res, grid, first, last)
                dr.scatter(result.array, dr.gather(mi.Float, volume, idx), voxel)
            dr.eval(result)

        sensor.film().data = result
        return result

    def _packed_voxels(self, res, grid, first, last):
        """Index in the packed volume and in the volume, for all voxels of the packets `first:last`"""
        first_slice, last_slice = first * PACKET, min(last * PACKET, res.z)
        i = dr.arange(mi.UInt32, (last_slice - first_slice) * res.y * res.x)
        yz = i // res.x
        x = i - yz * res.x
        z = yz // res.y
        y = yz - z * res.y
        packet = z // PACKET
        return (packet * grid.size + grid.index(x, y)) * PACKET + z - packet * PACKET, i + first_slice * res.y * res.x

    def _backward(self, scene, sensor, projector, grad_in):
        res = sensor.resolution()
        grid = _Grid(sensor)
        sigma_t = self._sigma_t(scene)
        row_slices, center_row = self._row_slices(grid, projector)
        paths = self._paths(scene, projector, grid, row_slices, center_row)
        result = dr.zeros(mi.Float, projector.active_size())
        if paths is None:
            return result
        # If only a part of the pixels is active, skip the packets without any of them
        sparse = projector.active_size() < np.prod(projector.size())

        for first, last in self._batches(sensor, grid, paths):
            volume = dr.zeros(mi.Float, (last - first) * grid.size * PACKET)
            idx, voxel = self._packed_voxels(res, grid, first, last)
            dr.scatter(volume, dr.gather(mi.Float, grad_in.array, voxel), idx)
            pixel_idx, valid = self._packed_index(projector, row_slices, paths, first, last)
            used = None
            if sparse:
                used = dr.zeros(mi.Bool, (last - first) * paths.n_rows)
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
            result += dr.gather(mi.Float, packed, pixel_idx, valid)
            dr.eval(result)

        return result * self._scale(sensor, projector)

mi.register_integrator("fastvolumeintegrator", FastVolumeIntegrator)
