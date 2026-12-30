"""
Fill in everything which is missing in a configuration.

Values which describe the real printer and resin (e.g. the radius of the vial) have no default, because a wrong value would lead to
patterns which look good in the simulation, but fail in the print.
"""
import copy
import os

import drjit as dr
import mitsuba as mi
import numpy as np

from drtvam.messages import warn
from drtvam.options import unknown_options

# The sensor is larger than the target by this factor, if it is not specified
SENSOR_MARGIN = 1.1

PROJECTOR_DEFAULTS = {'type': 'collimated', 'motion': 'circular', 'n_patterns': 400, 'resx': 400, 'resy': 400}
# Refractive index of glass
IOR_GLASS = 1.5
# The default height of the vials, if they are not very large
_HEIGHT = {'index_matched': 40., 'cylindrical': 40., 'square': 100., 'double_cylindrical': 40.}

_REQUIRED_VIAL = {
    'index_matched': {'r': "radius of the resin"},
    'cylindrical': {'r_int': "inner radius of the vial", 'r_ext': "outer radius of the vial"},
    'square': {'w_int': "inner width of the vial", 'w_ext': "outer width of the vial"},
    'double_cylindrical': {
        'r_int_outer': "inner radius of the outer vial",
        'r_ext_outer': "outer radius of the outer vial",
        'r_int_inner': "inner radius of the inner vial",
        'r_ext_inner': "outer radius of the inner vial",
        'ior_inside_inner': "refractive index inside of the inner vial",
    },
    'custom': {
        'filename_vial_outer': "mesh of the outer surface of the vial",
        'filename_vial_inner': "mesh of the inner surface of the vial",
    },
}
_LENS = {
    'aperture_radius': "radius of the aperture",
    'focus_distance': "distance from the projector to the focal plane",
    'distance': "distance from the projector to the axis of rotation",
}
_PIXEL_SIZE = "size of a pixel at the vial"


def complete_config(config):
    """
    Returns a copy of a configuration in which the defaults of the vial, the projector, the sensor, the loss and the optimizer are filled in.

    Raises an error which lists all missing values, if there is no reasonable default for them. Prints a warning for options which do not exist, and
    removes them.
    """
    config = copy.deepcopy(config)
    unknown = unknown_options(config, remove=True)
    # A missing value can be a typing error, so the error also contains the unknown options
    _check_required(config, unknown)
    for message in unknown:
        warn(message)

    vial, projector = config['vial'], config['projector']
    if vial['type'] in ('cylindrical', 'square', 'custom'):
        vial.setdefault('ior', IOR_GLASS)
    elif vial['type'] == 'double_cylindrical':
        vial.setdefault('ior_outer', IOR_GLASS)
        vial.setdefault('ior_inner', IOR_GLASS)
    if 'medium' in vial:
        vial['medium'].setdefault('albedo', 0.)

    for key, value in PROJECTOR_DEFAULTS.items():
        if not ('patterns' in projector and key in ('n_patterns', 'resx', 'resy')):
            projector.setdefault(key, value)
    if 'distance' not in projector and projector['type'] == 'collimated':
        # The value has no influence, as long as the rays start outside of the vial
        projector['distance'] = max(20., 1.5 * _outer_radius(vial))

    if vial['type'] == 'square' and 'filter_corner' in config:
        config['filter_corner'].setdefault('dist', vial['w_ext'] / 2)

    # The inhibitor models need a loss which knows the inhibitor
    config.setdefault('loss', {}).setdefault('type', 'threshold_inhibitor' if 'physical_model' in config else 'threshold')
    config.setdefault('optimizer', {}).setdefault('type', 'linear_lbfgs')
    config.setdefault('n_steps', 25)

    if vial['type'] == 'double_cylindrical':
        # The light crosses six surfaces until it reaches the resin behind the inner vial
        # A scattering resin needs much more, see `default_depth`
        if not vial.get('medium', {}).get('albedo', 0.):
            config.setdefault('max_depth', 8)
            config.setdefault('rr_depth', config['max_depth'])

    _check_values(config)
    if vial['type'] in _HEIGHT:
        # Only the ends of a very large target or vial are relevant, and they depend on the unit of the lengths
        _, bbox, _ = target_transform(config['target'])
        size = [2 * abs(bbox.min.z), 2 * abs(bbox.max.z), *(config.get(name, {}).get('scalez', 0.) for name in ('sensor', 'final_sensor'))]
        vial.setdefault('height', float(max(_HEIGHT[vial['type']], 4 * _outer_radius(vial), 2 * max(size))))

    for name in ('sensor', 'final_sensor'):
        if name == 'sensor' or name in config:
            config[name] = _complete_sensor(name, config)
    return config


def _check_values(config):
    """Raise an error for values which are not possible, for example a negative radius. Otherwise, the messages would be hard to understand later."""
    errors = []
    vial, projector, target = config['vial'], config['projector'], config['target']
    medium = vial.get('medium', {})

    def check(section, values, keys, condition, text):
        for key in keys:
            value = values.get(key)
            if value is None or isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                if isinstance(value, (str, bool)):
                    errors.append(f"'{section}.{key}'".replace("'.", "'") + f" = {value!r} has to be a number")
            elif not condition(value):
                errors.append(f"'{section}.{key}'".replace("'.", "'") + f" = {value} has to be {text}")

    positive = (lambda x: 0 < x < np.inf, "larger than 0")
    count = (lambda x: x >= 1 and x == int(x), "an integer of at least 1")
    if target.get('scale_and_center', True):
        check('target', target, ['size'], *positive)
    check('vial', vial, [key for key in vial if key in ('r', 'height') or key.startswith(('r_int', 'r_ext', 'w_int', 'w_ext', 'ior'))], *positive)
    check('vial.medium', medium, ['ior', 'extinction'], *positive)
    check('vial.medium', medium, ['albedo'], lambda x: 0 <= x < 1, "at least 0 and smaller than 1, because the resin has to absorb light")
    check('projector', projector, ['pixel_size', 'focus_distance', 'distance'], *positive)
    check('projector', projector, ['aperture_radius'], lambda x: 0 <= x < np.inf, "at least 0")
    check('projector', projector, ['fov'], lambda x: 0 < x < 180, "between 0 and 180 degrees")
    check('projector', projector, ['n_patterns', 'resx', 'resy', 'cropx', 'cropy'], *count)
    check('', config, ['n_steps'], lambda x: x >= 0 and x == int(x), "an integer of at least 0")
    check('', config, ['spp', 'spp_ref', 'spp_grad', 'max_depth', 'max_depth_ref'], *count)
    for name in ('sensor', 'final_sensor'):
        sensor = config.get(name, {})
        check(name, sensor, ['scalex', 'scaley', 'scalez'], *positive)
        check(f'{name}.film', sensor.get('film', {}), ['resx', 'resy', 'resz'], *count)

    order = {'cylindrical': ['r_int', 'r_ext'], 'square': ['w_int', 'w_ext'],
             'double_cylindrical': ['r_int_inner', 'r_ext_inner', 'r_int_outer', 'r_ext_outer']}.get(vial['type'], [])
    if not errors:
        for a, b in zip(order[:-1], order[1:]):
            if vial[a] >= vial[b]:
                errors.append(f"'vial.{a}' = {vial[a]} has to be smaller than 'vial.{b}' = {vial[b]}")
    if not errors and projector['motion'] == 'circular' and 'distance' in projector and projector['distance'] < _outer_radius(vial):
        errors.append(f"'projector.distance' = {projector['distance']} has to be larger than the distance of the vial from the axis of rotation, "
                      f"{_outer_radius(vial):.4g}. Otherwise, the projector is inside of the vial")
    if errors:
        raise ValueError("The configuration contains values which are not possible:\n" + "\n".join(f"  - {error}" for error in errors))


def target_transform(target):
    """Transform which scales the target to its `size` and moves it to `box_center_*`. Also returns the type of the file."""
    mesh_type = os.path.splitext(target['filename'])[1][1:]
    bbox = mi.load_dict({'type': mesh_type, 'filename': target['filename']}).bbox()
    if not target.get('scale_and_center', True):
        return mi.ScalarTransform4f(), bbox, mesh_type

    # First translate to the center of the bounding box, then scale to the size of the bounding box,
    # then translate to the position of the user (if there is one)
    center = mi.ScalarPoint3f(*[target.get(f'box_center_{axis}', 0.) for axis in 'xyz'])
    scale = target['size'] / dr.max(bbox.extents())
    to_world = mi.ScalarTransform4f().translate(center) @ mi.ScalarTransform4f().scale(scale) @ \
        mi.ScalarTransform4f().translate(-0.5 * (bbox.min + bbox.max))
    return to_world, mi.ScalarBoundingBox3f(to_world @ bbox.min, to_world @ bbox.max), mesh_type


def _check_required(config, unknown=()):
    missing = {}

    def section(parent, key, name):
        value = parent.setdefault(key, {})
        if not isinstance(value, dict):
            raise ValueError(f"'{name}' has to be a dictionary, but it is {value!r}.")
        return value

    def require(values, prefix, keys):
        missing.update({f"{prefix}.{key}".lstrip("."): text for key, text in keys.items() if key not in values})

    target = section(config, 'target', 'target')
    require(target, 'target', {'filename': "path of the target (.ply or .obj)"})
    if target.get('scale_and_center', True):
        require(target, 'target', {'size': "length of the longest side of the target"})

    vial = section(config, 'vial', 'vial')
    vial.setdefault('type', 'cylindrical')
    # There can be more vials and projectors, which are registered by the user
    if vial['type'] in _REQUIRED_VIAL:
        require(vial, 'vial', _REQUIRED_VIAL[vial['type']])
        medium = section(vial, 'medium', 'vial.medium')
        if vial['type'] != 'index_matched':
            require(medium, 'vial.medium', {'ior': "refractive index of the resin"})
        require(medium, 'vial.medium', {'extinction': "extinction coefficient of the resin (absorption and scattering)"})

    projector = section(config, 'projector', 'projector')
    projector.setdefault('type', PROJECTOR_DEFAULTS['type'])
    if projector['type'] in ('collimated', 'telecentric'):
        require(projector, 'projector', {'pixel_size': _PIXEL_SIZE})
    elif projector['type'] == 'lens' and 'fov' not in projector:
        require(projector, 'projector', {'pixel_size': f"{_PIXEL_SIZE}, or the field of view 'fov' in degrees"})
    if projector['type'] in ('lens', 'telecentric'):
        require(projector, 'projector', _LENS)

    if 'physical_model' in config and config['physical_model'].get('type') == 'inhibitor_diffusion':
        require(config, '', {'print_time': "duration of the print in seconds, for the diffusion"})
        require(config['physical_model'], 'physical_model', {
            'diffusion_coefficient': "diffusion coefficient of the inhibitor (length unit of the config squared per second)",
            'number_time_steps': "number of rotations of the vial during the print",
        })

    if missing:
        raise ValueError("The configuration is not complete. Please add\n" +
                         "\n".join(f"  - '{key}': {text}" for key, text in missing.items()) +
                         ''.join(f"\n{message}" for message in unknown))


def _outer_radius(vial):
    """Largest distance of the outer surface to the axis of rotation"""
    if vial['type'] == 'custom':
        vertices = mi.traverse(mi.load_dict({'type': 'ply', 'filename': vial['filename_vial_outer']}))['positions'].numpy().reshape(-1, 3)
        return float(np.hypot(vertices[:, 0], vertices[:, 1]).max())
    if vial['type'] == 'square':
        return vial['w_ext'] / np.sqrt(2)
    key = {'index_matched': 'r', 'cylindrical': 'r_ext', 'double_cylindrical': 'r_ext_outer'}.get(vial['type'])
    return vial.get(key, 0.)


def pixel_size(projector):
    """Size of a pixel, also if the field of view of a lens is specified"""
    if 'pixel_size' in projector:
        return float(np.ravel(projector['pixel_size'])[0])
    if projector['type'] == 'lens' and 'resx' in projector:
        return float(2 * np.tan(np.deg2rad(projector['fov']) / 2) * projector['focus_distance'] / projector['resx'])
    raise ValueError("Please add the 'sensor' (scalex, scaley, scalez, and the resolution of the 'film'). Without the size of a pixel, it "
                     "cannot be chosen automatically.")


def diffusion_distance(config):
    """Distance which the inhibitor can diffuse during the print (three standard deviations), or 0 without diffusion"""
    model = config.get('physical_model', {})
    if model.get('type') != 'inhibitor_diffusion':
        return 0.
    return 3 * np.sqrt(2 * model['diffusion_coefficient'] * config['print_time'])


def _interior(vial):
    """Half of the size of the interior of the vial. It is infinite if it is unknown."""
    if vial['type'] == 'custom':
        box = mi.load_dict({'type': 'ply', 'filename': vial['filename_vial_inner']}).bbox()
        return np.maximum(np.abs(np.array(box.min)), np.abs(np.array(box.max)))
    if vial['type'] == 'square':
        width = vial['w_int'] / 2
    else:
        key = {'index_matched': 'r', 'cylindrical': 'r_int', 'double_cylindrical': 'r_int_outer'}.get(vial['type'])
        width = vial.get(key, np.inf)
    return np.array([width, width, np.inf])


def _complete_sensor(name, config):
    """The voxels are as large as the pixels of the projector, and the volume is slightly larger than the target."""
    sensor = config.get(name, {})
    sensor.setdefault('type', 'dda')
    film = sensor.setdefault('film', {})
    film.setdefault('type', 'vfilm')

    axes = [(f'scale{axis}', f'res{axis}') for axis in 'xyz']
    if all(scale in sensor and res in film for scale, res in axes):
        return sensor

    pixel = pixel_size(config['projector'])
    half = None
    for i, (scale, res) in enumerate(axes):
        if res not in film:
            if scale in sensor:
                film[res] = 2 * max(1, round(sensor[scale] / (2 * pixel)))
            else:
                if half is None:
                    _, bbox, _ = target_transform(config['target'])
                    # The center of the sensor is always on the axis of rotation
                    half = np.maximum(np.abs(np.array(bbox.min)), np.abs(np.array(bbox.max)))
                    distance = diffusion_distance(config)
                    # The surrounding resin supplies new inhibitor. This is not possible outside of the vial
                    half = np.maximum(SENSOR_MARGIN * half, np.minimum(half + distance, _interior(config['vial'])))
                # Always an even number. Rounding errors should not add voxels
                film[res] = 2 * max(1, int(np.ceil(half[i] / pixel - 1e-3)))
        if scale not in sensor:
            # Without rounding errors in the messages and in the saved configuration
            sensor[scale] = float(f"{film[res] * pixel:.9g}")

    print(f"Automatic size of '{name}': {' x '.join(str(film[res]) for _, res in axes)} voxels, "
          f"{' x '.join(f'{sensor[scale]:.4g}' for scale, _ in axes)}")
    if half is not None and distance > 0:
        print(f"  This is larger than without diffusion, because the inhibitor of the resin up to {distance:.2g} around the target can diffuse into it "
              "during the print.")
    return sensor
