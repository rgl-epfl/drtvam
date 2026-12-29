"""
All options of a configuration file.

Most sections ignore an entry which they do not know. Without a warning, a typing error would mean that the default is used.
"""
import difflib

_RESOLUTION, _SCALE = {'resx', 'resy', 'resz'}, {'scalex', 'scaley', 'scalez'}
_LBFGS = {'lr', 'm', 'search_it', 'init_alpha'}
_WEIGHTS = {'K', 'M', 'weight_object', 'weight_void', 'weight_limit', 'weight_sparsity', 'reduction'}
_SECTIONS = {'target', 'vial', 'projector', 'sensor', 'final_sensor', 'loss', 'optimizer', 'physical_model', 'filter_corner',
             'psf_analysis'}

# The options of the top level
GENERAL = _SECTIONS | {
    'output', 'n_steps', 'fast_mode', 'filter_radon', 'spp_filter_radon', 'spp', 'spp_grad', 'spp_ref', 'regular_sampling',
    'transmission_only', 'max_depth', 'max_depth_ref', 'rr_depth', 'rr_depth_ref', 'progressive', 'time', 'print_time',
    'export_wasserstein_distance', 'ray_order'
}
TARGET = {'filename', 'size', 'scale_and_center', 'box_center_x', 'box_center_y', 'box_center_z'}
MEDIUM = {'ior', 'extinction', 'albedo', 'phase'}
OCCLUSION = {'filename', 'face_normals', 'bsdf'}
FILM = {'type', 'surface_aware'} | _RESOLUTION
FILTER_CORNER = {'dist', 'radius'}
PSF_ANALYSIS = {'x', 'y', 'index_pattern', 'intensity'}

# These sections have a `type`. The options for all types, and the additional ones of each type
VIAL = {'type', 'medium', 'occlusions', 'ior_surrounding'}, {
    'index_matched': {'r', 'height'},
    'cylindrical': {'r_int', 'r_ext', 'ior', 'height'},
    'square': {'w_int', 'w_ext', 'ior', 'height'},
    'double_cylindrical': {'r_int_outer', 'r_ext_outer', 'r_int_inner', 'r_ext_inner', 'ior_outer', 'ior_inner', 'ior_inside_inner',
                           'height'},
    'custom': {'filename_vial_outer', 'filename_vial_inner', 'ior'},
}
PROJECTOR = {'type', 'n_patterns', 'resx', 'resy', 'cropx', 'cropy', 'crop_offset_x', 'crop_offset_y', 'pixel_size', 'max_pattern_value',
             'patterns', 'filter_nonzero', 'motion', 'distance', 'clockwise', 'tilt', 'sampler'}, {
    'collimated': set(),
    'telecentric': {'aperture_radius', 'focus_distance'},
    'lens': {'aperture_radius', 'focus_distance', 'fov'},
}
SENSOR = {'type', 'film'} | _SCALE, {'dda': set(), 'delta': set(), 'ratio': {'majorant'}}
LOSS = {'type'}, {
    'l2': {'M', 'weight_sparsity', 'reduction'},
    'threshold': {'tl', 'tu'} | _WEIGHTS,
    'threshold_inhibitor': {'tp', 'top', 'tinhibitor'} | _WEIGHTS,
}
OPTIMIZER = {'type'}, {
    'linear_lbfgs': _LBFGS,
    'lbfgs': _LBFGS | {'wolfe'},
    'adam': {'lr', 'beta_1', 'beta_2', 'epsilon', 'mask_updates', 'promote_fp16', 'uniform', 'amsgrad'},
    'sgd': {'lr', 'momentum', 'nesterov', 'mask_updates', 'promote_fp16'},
}
PHYSICAL_MODEL = {'type', 'inhibitor_init'}, {'inhibitor': set(), 'inhibitor_diffusion': {'diffusion_coefficient', 'number_time_steps'}}


def unknown_options(config, remove=False):
    """
    Returns a message for each option of the configuration which does not exist. The configuration can be incomplete.

    Entries which start with an underscore are comments, for example `"_comment": "my first print"`. With `remove`, the unknown options are
    deleted from the configuration, because Mitsuba and the optimizers do not accept them. This includes the comments there.
    """
    messages, unknown = [], []

    def check(values, known, name, kind=''):
        if not isinstance(values, dict):
            return
        for key in values:
            if key.startswith('_'):
                if name.split('.')[0] in ('projector', 'sensor', 'final_sensor', 'optimizer', 'loss'):
                    unknown.append((values, key))
                continue
            if key in known:
                continue
            unknown.append((values, key))
            path = f'{name}.{key}' if name else key
            message = f"The option '{path}' does not exist{kind} and is ignored."
            similar = difflib.get_close_matches(key.lower(), {k.lower(): k for k in known}, 1, 0.7)
            sections = [section for section, options in _all_options().items() if key in options and section != name]
            if similar:
                original = next(k for k in known if k.lower() == similar[0])
                message += f" Did you mean '{f'{name}.' if name else ''}{original}'?"
            elif sections:
                message += f" It belongs to {' or '.join(repr(s) if s else 'the top level' for s in sections)}."
            messages.append(message)

    def check_type(name, options, default):
        values = config.get(name)
        if isinstance(values, dict):
            common, types = options
            kind = values.get('type', default)
            # The user can also register own types with other options
            if kind in types:
                check(values, common | types[kind], name, f" for the type '{kind}'")

    check(config, GENERAL, '')
    check(config.get('target'), TARGET, 'target')
    check_type('vial', VIAL, 'cylindrical')
    vial = config.get('vial')
    if isinstance(vial, dict):
        check(vial.get('medium'), MEDIUM, 'vial.medium')
        for i, occlusion in enumerate(vial.get('occlusions') or []):
            check(occlusion, OCCLUSION, f'vial.occlusions[{i}]')
    check_type('projector', PROJECTOR, 'collimated')
    for name in ('sensor', 'final_sensor'):
        check_type(name, SENSOR, 'dda')
        if isinstance(config.get(name), dict):
            check(config[name].get('film'), FILM, f'{name}.film')
    check_type('loss', LOSS, 'threshold_inhibitor' if 'physical_model' in config else 'threshold')
    check_type('optimizer', OPTIMIZER, 'linear_lbfgs')
    check_type('physical_model', PHYSICAL_MODEL, None)
    check(config.get('filter_corner'), FILTER_CORNER, 'filter_corner')
    for i, pixel in enumerate(config.get('psf_analysis') or []):
        check(pixel, PSF_ANALYSIS, f'psf_analysis[{i}]')
    if remove:
        for values, key in unknown:
            del values[key]
    return messages


def _all_options():
    """The options of all sections, to find the right one"""
    options = {'': GENERAL, 'target': TARGET, 'vial.medium': MEDIUM, 'sensor.film': FILM, 'filter_corner': FILTER_CORNER}
    for name, (common, types) in (('vial', VIAL), ('projector', PROJECTOR), ('sensor', SENSOR), ('loss', LOSS), ('optimizer', OPTIMIZER),
                                  ('physical_model', PHYSICAL_MODEL)):
        options[name] = common.union(*types.values())
    return options
