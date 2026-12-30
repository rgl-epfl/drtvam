import mitsuba as mi
import drjit as dr
import os
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from tqdm import tqdm

from drtvam.config import pixel_size

def iou_loss(pred, target, threshold=0.9):
    obj_mask = target.array > 0.
    thresholded = pred.array > threshold
    return mi.Float(dr.count(thresholded & obj_mask)) / dr.count(thresholded | obj_mask)


def mesh_positions_key(params, prefix=''):
    """Name of the vertex positions of a mesh in the parameters of the scene. Only for older scripts and the tutorials, use `prefix + 'positions'`."""
    return prefix + 'positions'


def iou_thresholds(pred, target, thresholds):
    """Same as `iou_loss` for many increasing thresholds, but it reads the volumes only once"""
    n = len(thresholds)
    values = mi.Float(thresholds)
    # Number of thresholds which are lower than the value
    index = dr.binary_search(0, n, lambda i: dr.gather(mi.Float, values, dr.minimum(i, n - 1), i < n) < pred.array)
    above = []
    for mask in (target.array > 0., target.array <= 0.):
        counts = dr.zeros(mi.UInt32, n + 1)
        dr.scatter_add(counts, mi.UInt32(1), index, mask)
        # All voxels with a value above each threshold
        above.append(np.cumsum(counts.numpy()[::-1].astype(np.int64))[::-1])
    (objects, *hits), (_, *wrong) = above
    return np.array(hits) / np.maximum(objects + np.array(wrong), 1)


def wasserstein_distance_volumes(target, vol):
    from scipy.stats import wasserstein_distance

    obj_mask = target.numpy().flatten() > 0.
    voxels_final = vol.numpy().flatten()

    p = voxels_final[obj_mask]
    q = voxels_final[~obj_mask]

    return wasserstein_distance(p, q)


def pattern_efficiencies(patterns, visible):
    """
    How much light of the DMD is used, if the brightest pixel of all patterns has the maximum brightness?

    Returns the pattern efficiency, which only considers the pixels which see the target (their indices are `visible`), and the total
    efficiency, which considers all pixels of all patterns.
    """
    patterns = np.asarray(patterns)
    maximum = patterns.max()
    if maximum <= 0:
        return 0., 0.
    seen = patterns.ravel()[visible]
    pattern_efficiency = seen.mean(dtype=np.float64) / maximum if len(seen) > 0 else 0.
    return float(pattern_efficiency), float(patterns.mean(dtype=np.float64) / maximum)


def calculate_absorbed_dose(config, total_efficiency, target, vol, patterns):
    pixel = pixel_size(config["projector"])

    # projected intensity in drtvam units
    projected_intensity_drtvam_units = dr.sum(patterns) * pixel**2
    voxel_volume = (config["sensor"]["scalex"] / config["sensor"]["film"]["resx"] * \
                    config["sensor"]["scaley"] / config["sensor"]["film"]["resy"] * \
                    config["sensor"]["scalez"] / config["sensor"]["film"]["resz"])

    # absorbed intensity in target in drtvam units
    absorbed_intensity_target_drtvam_units = dr.sum(vol * target) * voxel_volume


    # amount of target voxels times voxel volume to get total volume of target
    # this is in units of meter
    total_voxel_volume_target = dr.sum(target) * voxel_volume * 1e-3**3

    # this ratio value needs to be between 0 and 1
    # it describes how much of the projected intensity is absorbed in the target volume
    # print("ratio", absorbed_intensity_target_drtvam_units / projected_intensity_drtvam_units)
    # unitless
    ratio = absorbed_intensity_target_drtvam_units / projected_intensity_drtvam_units

    # needs need to be multiplied with total power of DMD times printing_time
    # to obtain J/m^3. Right now the units are 1/m^3
    absorbed_dose = total_efficiency * ratio / total_voxel_volume_target
    return float(np.asarray(absorbed_dose).item())


def bhattacharyya_distance_coefficient(target, vol):
    # Create bins
    num_bins = 100
    bins = np.linspace(0, 1.5, num_bins)

    obj_mask = target.numpy().flatten() > 0.
    voxels_final = vol.numpy().flatten()

    # Get values inside and outside object
    p = voxels_final[obj_mask]
    q = voxels_final[~obj_mask]

    # Create histograms
    p_b, _ = np.histogram(p, bins)
    q_b, _ = np.histogram(q, bins)

    # Normalize to probabilities
    p_b = p_b / np.sum(p_b)
    q_b = q_b / np.sum(q_b)

    # Calculate Bhattacharyya coefficient with epsilon
    bc = np.sum(np.sqrt(p_b * q_b))

    # Calculate distance with epsilon to avoid log(0)
    bd = -np.log(bc)

    return bd, bc



def reshape_grid(array):
    if len(array.shape) == 3:
        n, h, w = array.shape
        c = 1
    elif len(array.shape) == 4:
        n, h, w, c = array.shape
    else:
        raise ValueError(f"Invalid array shape: {array.shape}")

    rows = int(np.ceil(np.sqrt(n)))
    # Add padding to make the grid square
    array_new = np.zeros((rows**2, h, w, c), dtype=np.float32)
    array_new[:n] = array.reshape((n, h, w, c))

    return array_new.reshape((rows, rows, h, w, c)).swapaxes(1, 2).reshape((rows*h, rows*w, c))

def save_img(img, path):
    assert type(img) == mi.TensorXf or isinstance(img, np.ndarray)
    if len(img.shape) == 2:
        bmp = mi.Bitmap(img[..., None])
    elif len(img.shape) == 3:
        bmp = mi.Bitmap(img)
    else:
        raise ValueError("Invalid image shape")
    bmp.write(path)

class _ParallelDeflate:
    """Same interface as `zlib.compressobj`, but compresses blocks of the data in parallel. The result is a normal deflate stream."""
    BLOCK = 2**20

    def __init__(self, pool):
        self.pool = pool

    @staticmethod
    def _compress(block, end=zlib.Z_SYNC_FLUSH):
        compressor = zlib.compressobj(1, zlib.DEFLATED, -zlib.MAX_WBITS)
        return compressor.compress(block) + compressor.flush(end)

    def compress(self, data):
        data = memoryview(data)
        return b''.join(self.pool.map(self._compress, (data[i:i + self.BLOCK] for i in range(0, len(data), self.BLOCK))))

    def flush(self):
        return self._compress(b'', zlib.Z_FINISH)


def save_npz(path, **arrays):
    """Same as `np.savez_compressed`, but with a fast compression. The file size is almost the same for patterns."""
    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool, zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as file:
        for name, array in arrays.items():
            with file.open(name + '.npy', 'w', force_zip64=True) as f:
                # This is not a public attribute of Python. Without it, the file is the same, but the compression is slower
                if hasattr(f, '_compressor'):
                    f._compressor = _ParallelDeflate(pool)
                np.lib.format.write_array(f, array, allow_pickle=False)

def save_npz_uint8(path, patterns, maximum):
    """
    Same as `save_npz(path, patterns=(patterns / maximum * 255).astype(np.uint8))`, but it converts one pattern after the other.

    The patterns can need several GB. If the free memory is fragmented, Linux needs many seconds to provide it for each large copy.
    """
    normalized = np.empty(patterns.shape[1:], patterns.dtype)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as file, file.open('patterns.npy', 'w', force_zip64=True) as f:
        np.lib.format.write_array_header_1_0(f, {'descr': '|u1', 'fortran_order': False, 'shape': patterns.shape})
        for pattern in patterns:
            np.divide(pattern, maximum, out=normalized)
            normalized *= 255
            f.write(normalized.astype(np.uint8).tobytes())


def save_vol(vol, path):
    if isinstance(vol, mi.TensorXf):
        vol = vol.numpy()
    elif not isinstance(vol, np.ndarray):
        raise ValueError(f"Invalid volume type: '{type(vol)}'")

    mi.Bitmap(reshape_grid(vol)).write(path)


def histogram(values, edges, active):
    """
    Same as `np.histogram(values[active], edges)[0]`, but calculated on the GPU if a GPU variant is used.
    `values` and `active` are flat Dr.Jit arrays.
    """
    n = len(edges) - 1
    # `edges` has double precision. Round it up to get the smallest value of each bin in single precision
    lower = edges.astype(np.float32)
    lower = np.where(lower < edges, np.nextafter(lower, np.float32(np.inf)), lower)
    lower_dr = mi.Float(lower)
    # The last bin includes its upper edge, so this one is rounded down
    upper = lower[-1] if lower[-1] == edges[-1] else np.nextafter(lower[-1], np.float32(-np.inf))
    active = active & (values >= float(lower[0])) & (values <= float(upper))
    index = dr.binary_search(0, n, lambda i: dr.gather(mi.Float, lower_dr, i) <= values) - 1
    counts = dr.zeros(mi.UInt32, n)
    dr.scatter_add(counts, mi.UInt32(1), index, active)
    return counts.numpy()


def _power_of_ten(value, _):
    """Label for a logarithmic axis, for example 10². It does not need the math text of matplotlib, which loads many fonts."""
    exponent = np.log10(value)
    if abs(exponent - round(exponent)) > 1e-6:
        return ""
    return "10" + str(round(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def save_histogram(vol, target, filename, pattern_efficiency, total_efficiency, iou, thresholds, best_threshold, best_threshold_normalized,
                   dose):
    # Set font to Computer Modern and increase size
    plt.rcParams['font.size'] = 16
    plt.rcParams['axes.labelsize'] = 18
    plt.rcParams['axes.titlesize'] = 18
    plt.rcParams['xtick.labelsize'] = 16
    plt.rcParams['ytick.labelsize'] = 16
    plt.rcParams['legend.fontsize'] = 16

    fig = plt.figure(figsize=(12, 7), dpi=300)  # Increased DPI for higher quality

    obj_mask = target.array > 0.
    bins = np.linspace(0, 1.2, 200)

    # Faster than `plt.hist`
    for mask, label in ((obj_mask, "Object"), (~obj_mask, "Empty")):
        plt.stairs(histogram(vol.array, bins, mask), bins, fill=True, label=label, alpha=0.55)

    plt.xlim([0, 1.2])

    plt.title(f"Pattern efficiency ρ = {pattern_efficiency:.2%}, total efficiency η = {total_efficiency:.2%}\n"
              f"IoU = {iou:.4f} at threshold = {thresholds[best_threshold]:.3f}, target dose = {dose:.0f} m⁻³", pad=20)

    plt.yscale('log')
    plt.gca().yaxis.set_major_formatter(_power_of_ten)
    plt.gca().yaxis.set_minor_formatter(NullFormatter())
    plt.ylabel("# Voxels", labelpad=10)
    plt.xlabel("Received dose", labelpad=10)
    plt.legend(framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    plt.tight_layout()

    # Save as both PDF and PNG
    base_filename = filename.rsplit('.', 1)[0]
    plt.savefig(f"{base_filename}.pdf", dpi=300, format='pdf')
    plt.savefig(f"{base_filename}.png", dpi=300, facecolor='white', format='png')
    plt.close(fig)


def discretize(scene, sensor=0):
    """
    Given a scene containing a target shape, this function converts
    it to a binary occupancy grid, to be used as the reference for optimization.
    """
    if isinstance(sensor, int):
        sensor = scene.sensors()[sensor]

    target_shape = None
    for shape in scene.shapes():
        if dr.hint(shape.id() == 'target', mode='scalar'):
            target_shape = shape
    if target_shape is None:
        raise ValueError("No target shape found in the scene")

    bbox = target_shape.bbox()

    target_scene = mi.load_dict({
        'type': 'scene',
        'target': target_shape,
    })

    res = sensor.resolution()
    voxel_size = sensor.bbox.extents() / mi.Vector3f(res.x, res.y, res.z)

    xx = dr.arange(mi.Float, res.x)
    yy = dr.arange(mi.Float, res.y)
    zz = dr.arange(mi.Float, res.z)
    z_idx, y_idx, x_idx = dr.meshgrid(zz, yy, xx, indexing='ij')

    pos = sensor.bbox.min + (0.5 + mi.Point3f(x_idx, y_idx, z_idx)) * voxel_size

    sampler = mi.load_dict({'type': 'independent'})
    sampler.seed(0, dr.width(pos))

    ray = mi.Ray3f(pos, mi.warp.square_to_uniform_sphere(sampler.next_2d()))
    active = dr.all((ray.o > bbox.min) & (ray.o < bbox.max))

    si = target_scene.ray_intersect(ray, active=active)

    inside = si.is_valid() & (si.shape == mi.ShapePtr(target_shape)) & (dr.dot(si.n, ray.d) > 0)

    voxels = dr.zeros(mi.TensorXf, shape=(res.z, res.y, res.x, 1))
    voxels.array[inside] = 1.0

    return voxels

def get_mesh_transform(filename, print_size, size=None):
    """
    Params
    ------

    filename: str
        Path to the mesh file

    print_size: mi.Point3f
        Size of the printable volume

    size: float
        Size of the object in the grid. If None, the object is scaled to fit the grid as tightly as possible.
    """
    ext = os.path.splitext(filename)[1][1:]
    if not ext in ['ply', 'obj']:
        raise ValueError(f"Unsupported extension: '{ext}', only PLY and OBJ meshes are supported.")

    shape = mi.load_dict({
            'type': ext,
            'filename': filename
    })
    params = mi.traverse(shape)
    bbox = shape.bbox()
    ext_max = dr.max(bbox.extents())
    if size is None:
        # Scale the object to fit the grid as tightly as possible
        # Align the largest dimension with the z-axis
        # This is because the printing volume is taller than it is wide because of refractions.
        axis_max = dr.select(bbox.extents() == ext_max, 1., 0.)

        if dr.any(axis_max != mi.ScalarVector3f(0, 0, 1)):
            rot_axis = dr.cross(axis_max, mi.ScalarVector3f(0, 0, 1))
            rot_mat = mi.ScalarTransform4f().rotate(rot_axis, 90.)
        else:
            rot_mat = mi.ScalarTransform4f(1.)

        # Find the enclosing circle of the object in the XY plane
        v = params['positions'].numpy().reshape((-1, 3))
        mask = (axis_max.numpy() != np.ones(3))
        v_2d = v[:, mask]
        import miniball
        mb = miniball.Miniball(v_2d)
        c = np.zeros(3)
        c[mask] = mb.center()
        c[~mask] = 0.5 * (bbox.min + bbox.max).numpy()[~mask]
        r = np.sqrt(mb.squared_radius())

        tr = mi.ScalarTransform4f().translate(-c)
        scale = mi.Point3f()
        scale.z = print_size.z / ext_max # Scale factor so the height fits on the DMD
        scale.xy = 0.5 * print_size.xy / r # Scale factor so the enclosing circle fits in the grid
        scale = mi.ScalarTransform4f().scale(dr.min(scale)[0])
        to_world = scale @ rot_mat @ tr
    else:
        if dr.any(size > print_size):
            raise ValueError("The size of the object is larger than the printable volume.")
        c = 0.5 * (bbox.min + bbox.max)
        to_world = mi.ScalarTransform4f().scale(size / ext_max) @ mi.ScalarTransform4f().translate(-c)

    return to_world

