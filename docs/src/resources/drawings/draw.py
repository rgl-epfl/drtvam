"""Draws the figures of the vials and the projectors for the documentation: python draw.py"""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

RESIN, WALL, INSIDE, BLACK, GREY = '#cfe4fb', '#8f9aa6', '#fbe7c0', '#1f2328', '#5b6570'
# Keep the text as text, such that the files are small
plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'drtvam'})
MONO = {'family': 'monospace', 'fontsize': 10.5, 'color': BLACK}
HERE = os.path.dirname(os.path.abspath(__file__))


def axes(ax):
    # The labels can be outside, because the figure is cropped to its content
    ax.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), aspect='equal')
    ax.axis('off')


def dimension(ax, start, end, text, offset=(0, 0.09), **kwargs):
    """A line with two arrows and a label"""
    ax.annotate('', end, start, arrowprops={'arrowstyle': '<|-|>', 'color': BLACK, 'lw': 1.3, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 10})
    middle = (np.add(start, end) / 2 + offset)
    ax.text(*middle, text, **MONO | {'ha': 'center', 'va': 'center'} | kwargs)


def label(ax, point, position, text, **kwargs):
    """A label outside of the vial with a line to `point`"""
    ax.annotate(text, point, position, arrowprops={'arrowstyle': '-', 'color': GREY, 'lw': 1, 'shrinkA': 2, 'shrinkB': 0}, va='center', **MONO | kwargs)
    ax.plot(*point, 'o', color=GREY, ms=3.5)


def radius(ax, r, angle, text, position=0.5, side=0.1, **kwargs):
    """Radius from the axis of rotation"""
    d = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    ax.annotate('', r * d, (0, 0), arrowprops={'arrowstyle': '-|>', 'color': BLACK, 'lw': 1.3, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 10})
    ax.text(*(position * r * d + side * np.array([-d[1], d[0]])), text, **MONO | {'ha': 'center', 'va': 'center'} | kwargs)


def axis(ax):
    ax.plot(0, 0, 'o', color=BLACK, ms=4.5, zorder=5)


def save(name, draw):
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    axes(ax)
    draw(ax)
    path = os.path.join(HERE, f'{name}.svg')
    fig.savefig(path, facecolor='white', bbox_inches='tight', pad_inches=0.08, metadata={'Date': None})
    plt.close(fig)
    # `monospace` is not available in all browsers with the same width
    with open(path) as f:
        text = f.read().replace("monospace", "'DejaVu Sans Mono', Menlo, Consolas, 'Liberation Mono', monospace")
    with open(path, 'w') as f:
        f.write(re.sub(r' +\n', '\n', text))


def cylindrical(ax):
    ax.add_patch(Circle((0, 0), 1.2, fc=WALL, ec=BLACK, lw=1))
    ax.add_patch(Circle((0, 0), 1., fc=RESIN, ec=BLACK, lw=1))
    radius(ax, 1., 125, 'r_int', side=0.3)
    radius(ax, 1.2, 0, 'r_ext', side=0.12, position=0.42)
    label(ax, (0.35, -0.55), (1.5, -1.1), 'medium.ior\n(resin)')
    label(ax, (0.78, 0.78), (1.5, 1.05), 'ior (wall)')
    ax.text(-2.45, -1.15, 'ior_surrounding\n(air or bath)', **MONO)
    axis(ax)


def index_matched(ax):
    ax.add_patch(Circle((0, 0), 1.1, fc=RESIN, ec=BLACK, lw=1, ls='--'))
    radius(ax, 1.1, 0, 'r')
    label(ax, (0.35, -0.55), (1.5, -1.1), 'medium (resin)')
    label(ax, (0.78, 0.78), (1.5, 1.05), 'no wall,\nno refraction')
    axis(ax)


def square(ax):
    ax.add_patch(Rectangle((-1.05, -1.05), 2.1, 2.1, fc=WALL, ec=BLACK, lw=1))
    ax.add_patch(Rectangle((-0.87, -0.87), 1.74, 1.74, fc=RESIN, ec=BLACK, lw=1))
    dimension(ax, (-0.87, 0.35), (0.87, 0.35), 'w_int', (0, 0.12))
    dimension(ax, (-1.05, 1.22), (1.05, 1.22), 'w_ext', (0, 0.13))
    for x in (-1.05, 1.05):
        ax.plot([x, x], [1.08, 1.3], color=GREY, lw=0.8)
    label(ax, (0.35, -0.5), (1.5, -0.9), 'medium.ior\n(resin)')
    label(ax, (0.96, 0.7), (1.5, 0.75), 'ior (wall)')
    ax.text(-2.75, -0.95, 'ior_surrounding\n(air or bath)', **MONO)
    axis(ax)


def double_cylindrical(ax):
    for r, color in ((1.35, WALL), (1.2, RESIN), (0.62, WALL), (0.48, INSIDE)):
        ax.add_patch(Circle((0, 0), r, fc=color, ec=BLACK, lw=1))
    for r, angle, text, position in ((1.35, 72, 'r_ext_outer', (1.75, 1.32)), (1.2, 25, 'r_int_outer', (1.75, 0.68)),
                                     (0.62, 180, 'r_ext_inner', (-3.05, 0.35)), (0.48, 232, 'r_int_inner', (-3.05, -0.55))):
        d = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        ax.annotate('', r * d, (0, 0), arrowprops={'arrowstyle': '-|>', 'color': BLACK, 'lw': 1.3, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 10})
        ax.annotate(text, r * d, position, va='center', arrowprops={'arrowstyle': '-', 'color': BLACK, 'lw': 0.8, 'ls': ':', 'shrinkA': 2, 'shrinkB': 0}, **MONO)
    label(ax, (0.2, -0.25), (1.75, 0.05), 'ior_inside_inner')
    label(ax, (0.33, -0.44), (1.75, -0.4), 'ior_inner (wall)')
    label(ax, (0.55, -0.75), (1.75, -0.85), 'medium.ior (resin)')
    label(ax, (0.7, -1.06), (1.75, -1.3), 'ior_outer (wall)')
    ax.text(-3.05, -1.3, 'ior_surrounding\n(air or bath)', **MONO)
    axis(ax)


def custom(ax):
    t = np.linspace(0, 2 * np.pi, 400)
    r = 1 + 0.09 * np.cos(3 * t) + 0.05 * np.sin(5 * t)
    outer, inner = np.stack([1.25 * r * np.cos(t), 1.12 * r * np.sin(t)], 1), np.stack([0.98 * np.cos(t), 0.8 * np.sin(t)], 1)
    ax.add_patch(Polygon(outer, fc=WALL, ec=BLACK, lw=1.6))
    ax.add_patch(Polygon(inner, fc=RESIN, ec=BLACK, lw=1.6))
    label(ax, outer[45], (1.5, 1.2), 'filename_vial_outer')
    label(ax, inner[25], (1.5, 0.55), 'filename_vial_inner')
    label(ax, (1.1, -0.35), (1.5, -0.45), 'ior (wall)')
    label(ax, (0.35, -0.45), (1.5, -1.05), 'medium.ior\n(resin)')
    ax.text(-2.85, -1.15, 'ior_surrounding\n(air or bath)', **MONO)
    axis(ax)


def filter_corner(ax):
    ax.add_patch(Rectangle((-1.05, -1.05), 2.1, 2.1, fc=WALL, ec=BLACK, lw=1))
    ax.add_patch(Rectangle((-0.87, -0.87), 1.74, 1.74, fc=RESIN, ec=BLACK, lw=1))
    for x in (-1.05, 1.05):
        for y in (-1.05, 1.05):
            ax.add_patch(Circle((x, y), 0.3, fc='#f4723055', ec='#d1480c', lw=1.3))
    # The left ray hits the vial in the circle
    for x, end, color, text in ((-0.85, 1.05, '#d1480c', 'not used'), (0.1, 1.05, '#1f7a3d', 'used')):
        ax.annotate('', (x, end), (x, 1.75), arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': 2, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 13})
        ax.text(x, 1.86, text, ha='center', **MONO | {'color': color})
    for start, end in (((0, 0), (1.05, 0)), ((0, 0), (0, -1.05))):
        ax.annotate('', end, start, arrowprops={'arrowstyle': '-|>', 'color': BLACK, 'lw': 1.3, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 10})
    ax.text(0.45, 0.12, 'dist', ha='center', **MONO)
    ax.text(-0.08, -0.5, 'dist', ha='right', va='center', **MONO)
    ax.annotate('', (1.05 + 0.3 * np.cos(0.6), 1.05 + 0.3 * np.sin(0.6)), (1.05, 1.05),
                arrowprops={'arrowstyle': '-|>', 'color': BLACK, 'lw': 1.3, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 10})
    ax.text(1.42, 1.3, 'radius', **MONO)
    axis(ax)


def side(ax):
    ax.add_patch(Rectangle((-0.75, -1.2), 1.5, 2.4, fc=WALL, ec=BLACK, lw=1))
    ax.add_patch(Rectangle((-0.6, -1.2), 1.2, 2.4, fc=RESIN, ec=BLACK, lw=1))
    ax.plot([0, 0], [-1.42, 1.42], color=BLACK, lw=1, ls='-.')
    ax.add_patch(Rectangle((-0.28, -0.3), 0.56, 0.6, fc='#f47230', ec=BLACK, lw=1))
    dimension(ax, (-1.05, -1.2), (-1.05, 1.2), 'height', (-0.12, 0), ha='right')
    for y in (-1.2, 1.2):
        ax.plot([-1.15, -0.78], [y, y], color=GREY, lw=0.8)
    label(ax, (0.2, 0.1), (1.3, 0.55), 'target')
    label(ax, (0, 0), (1.3, 0), '(0, 0, 0)')
    label(ax, (0, 1.32), (1.3, 1.25), 'z, axis of rotation')
    label(ax, (0.45, -0.8), (1.3, -0.8), 'medium (resin)')


# Projectors: the DMD is on the left, and the vial on the right. All of them have a 1:1 imaging, so the image in the printing plane (at the
# axis of rotation) is as large as the DMD. The refraction of the vial is not shown.
RAYS = ('#1f7a3d', '#2563eb', '#d1480c')
HEIGHT, VIAL = 0.6, 0.95


def optics(ax, dmd, axis_x):
    """DMD, vial and printing plane"""
    ax.set(xlim=(dmd - 0.3, axis_x + 1.1), ylim=(-1.85, 1.45))
    ax.figure.set_size_inches(1.24 * (axis_x + 1.4 - dmd), 1.24 * 3.3)
    ax.add_patch(Circle((axis_x, 0), VIAL, fc=WALL, ec=BLACK, lw=1))
    ax.add_patch(Circle((axis_x, 0), VIAL - 0.1, fc=RESIN, ec=BLACK, lw=1))
    ax.plot([axis_x, axis_x], [-1.2, 1.2], color=GREY, lw=1.2, ls='--')
    ax.text(axis_x, 1.3, 'printing plane', ha='center', **MONO)
    ax.plot([dmd - 0.05, axis_x + 1.05], [0, 0], color=GREY, lw=0.7, ls='-.', zorder=0)
    ax.add_patch(Rectangle((dmd - 0.1, -HEIGHT), 0.1, 2 * HEIGHT, fc=BLACK, ec=BLACK))
    ax.text(dmd - 0.05, 1.3, 'DMD', ha='center', **MONO)
    # The image has the same size
    ax.plot([axis_x, axis_x], [-HEIGHT, HEIGHT], color=BLACK, lw=2.5, zorder=4)
    ax.plot(axis_x, 0, 'o', color='white', mec=BLACK, ms=5.5, zorder=6)


def lens(ax, x, half, text):
    ax.annotate('', (x, half), (x, -half), arrowprops={'arrowstyle': '<->', 'color': BLACK, 'lw': 1.8, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 13})
    ax.text(x, half + 0.12, text, ha='center', va='bottom', **MONO)


def below(ax, start, end, text, y=-1.25, **kwargs):
    for x in (start, end):
        ax.plot([x, x], [y - 0.07, y + 0.07], color=GREY, lw=0.8)
    dimension(ax, (start, y), (end, y), text, (0, -0.13), **kwargs)


def beam(ax, points, color):
    """A bundle of rays between its two outer rays, which are given as lists of points"""
    lower, upper = (np.array(p) for p in points)
    ax.fill(*np.concatenate([lower, upper[::-1]]).T, color=color, alpha=0.18, lw=0)
    for line in (lower, upper):
        ax.plot(*line.T, color=color, lw=1)


def collimated(ax):
    dmd, x = -3.2, 0.
    optics(ax, dmd, x)
    for y in np.linspace(-HEIGHT, HEIGHT, 7):
        ax.plot([dmd, x + 0.95 * np.cos(np.arcsin(y / VIAL))], [y, y], color=RAYS[0], lw=1.3, zorder=3)
    ax.text(-1.85, 0.75, 'parallel rays', ha='center', color=RAYS[0], **{k: v for k, v in MONO.items() if k != 'color'})
    below(ax, dmd, x, 'distance (no influence)')
    dimension(ax, (dmd - 0.3, -HEIGHT), (dmd - 0.3, HEIGHT), 'resx * pixel_size', (-0.13, 0), rotation=90)


def telecentric(ax):
    # The radius of the cone at lens 2 is the same as the one of the aperture
    f, r = 1.95, 0.3
    dmd, lens1, stop, lens2, x = np.arange(5) * f - 4 * f
    optics(ax, dmd, x)
    for y, color in zip((HEIGHT, 0, -HEIGHT), RAYS):
        # A cone from the DMD, a parallel beam through the aperture, and a cone to the inverted image
        beam(ax, [[(dmd, y), (lens1, y + s * r), (stop, s * r), (lens2, -y + s * r), (x, -y)] for s in (-1, 1)], color)
    for position, name in ((lens1, 'lens 1'), (lens2, 'lens 2')):
        lens(ax, position, 1.05, name)
    for s in (-1, 1):
        ax.plot([stop, stop], [s * r, s * 0.9], color=BLACK, lw=4, solid_capstyle='butt')
    ax.text(stop, 1.02, 'aperture', ha='center', **MONO)
    dimension(ax, (stop + 0.13, 0), (stop + 0.13, r), '', (0, 0))
    ax.text(stop + 0.13, 0.72, 'aperture_radius', va='center', **MONO)
    ax.plot([stop + 0.13, stop + 0.3], [r / 2, 0.62], color=GREY, lw=0.8)
    for i, start in enumerate((dmd, lens1, stop)):
        below(ax, start, start + f, 'f')
    below(ax, lens2, x, 'focus_distance = f')
    below(ax, lens2, x, 'distance', y=-1.62)


def single_lens(ax):
    f, r = 1.35, 0.42
    dmd, position, x = -4 * f, -2 * f, 0.
    optics(ax, dmd, x)
    for y, color in zip((HEIGHT, 0, -HEIGHT), RAYS):
        # The image is inverted, and has the same size because both distances are 2 f
        beam(ax, [[(dmd, y), (position, s * r), (x, -y)] for s in (-1, 1)], color)
    lens(ax, position, 0.62, 'lens')
    dimension(ax, (position + 0.1, 0), (position + 0.1, r), '', (0, 0))
    ax.text(position + 0.2, 0.62, 'aperture_radius', va='center', **MONO)
    below(ax, dmd, position, '2 f')
    below(ax, position, x, 'focus_distance = 2 f')
    below(ax, position, x, 'distance', y=-1.62)


TARGET, WRONG, RIGHT = '#f47230', '#b3261e', '#1f7a3d'


def check(ax):
    """Seen from the top: on the left everything is correct, and on the right are four mistakes"""
    ax.set(xlim=(-1.3, 8.2), ylim=(-1.9, 1.65))
    ax.figure.set_size_inches(9.5, 3.55)
    shape = np.array([(-0.5, -0.32), (0.3, -0.32), (0.55, 0.), (0.3, 0.32), (-0.5, 0.32)])

    def number(x, y, i):
        ax.text(x, y, str(i), ha='center', va='center', zorder=9, **MONO | {'color': 'white', 'fontsize': 9.5, 'weight': 'bold'},
                bbox={'boxstyle': 'circle,pad=0.25', 'fc': WRONG, 'ec': 'white', 'lw': 1})

    def setup(x, height, position, box, cells, color, title):
        ax.add_patch(Circle((x, 0), 1.2, fc=WALL, ec=BLACK, lw=1))
        ax.add_patch(Circle((x, 0), 1.05, fc=RESIN, ec=BLACK, lw=1))
        ax.add_patch(Polygon(shape + [x + position[0], position[1]], fc=TARGET, ec=BLACK, lw=1, zorder=3))
        ax.add_patch(Rectangle((x - 2.25, -height), 0.12, 2 * height, fc=BLACK, ec=BLACK))
        for y in np.linspace(-height, height, 9 if height > 0.5 else 4):
            ax.plot([x - 2.13, x + 1.2 * np.cos(np.arcsin(y / 1.2))], [y, y], color='#3a8f5a', lw=1, zorder=4, alpha=0.75)
        # The voxels
        ax.vlines(x + np.linspace(-box[0], box[0], cells[0] + 1), -box[1], box[1], color=BLACK, lw=0.5, alpha=0.55, zorder=5)
        ax.hlines(np.linspace(-box[1], box[1], cells[1] + 1), x - box[0], x + box[0], color=BLACK, lw=0.5, alpha=0.55, zorder=5)
        ax.add_patch(Rectangle((x - box[0], -box[1]), 2 * box[0], 2 * box[1], fc='none', ec=BLACK, lw=1.5, ls='--', zorder=6))
        ax.text(x - 0.5, 1.45, title, ha='center', **MONO | {'color': color, 'fontsize': 12, 'weight': 'bold'})

    setup(1., 0.62, (0, 0), (0.62, 0.42), (12, 8), RIGHT, 'correct')
    ax.text(-1.19, 0.8, 'projector', ha='center', **MONO)
    label(ax, (1.35, -0.15), (1.3, -1.6), 'target', ha='center')
    label(ax, (0.55, -0.42), (0.1, -1.6), 'sensor', ha='center')
    label(ax, (1.72, -0.75), (2.35, -1.6), 'resin', ha='center')
    setup(6.2, 0.2, (0.68, 0.), (0.5, 0.42), (3, 8), WRONG, 'four mistakes')
    number(3.72, 0., 1)
    number(6.95, 0.22, 2)
    number(7.42, 0., 3)
    number(5.87, -0.62, 4)


if __name__ == '__main__':
    for function in (check, cylindrical, index_matched, square, double_cylindrical, custom, filter_corner, side, collimated, telecentric, single_lens):
        save(function.__name__, function)
