"""Draws the figures of the vials for the documentation: python draw.py"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

RESIN, WALL, INSIDE, BLACK, GREY = '#cfe4fb', '#8f9aa6', '#fbe7c0', '#1f2328', '#5b6570'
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
    fig.savefig(os.path.join(HERE, f'{name}.png'), dpi=150, facecolor='white', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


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


if __name__ == '__main__':
    for function in (cylindrical, index_matched, square, double_cylindrical, custom, side):
        save(function.__name__, function)
