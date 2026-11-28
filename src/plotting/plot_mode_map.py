import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.patches as mpatches

from src.cuda_sweep.errors import errors
from src.plotting.color_maps import SYMMETRY_TYPES_TO_COLOR, CHARSETS_TO_COLOR


##### Kneadings color maps #####

def set_binary_contrast_color_map(system_dim, kneadings_len):
    # простой способ, но не гарантирует контрастных цветов
    # color_map_levels = system_dim ** kneadings_len
    # blue = np.linspace(0.01, 1, color_map_levels)
    # red = 1 - blue
    # green = np.random.random(color_map_levels) * 0.8 + 0.1
    # RGB = np.column_stack((red, green, blue))
    # custom_cmap = colors.ListedColormap(RGB)
    # return custom_cmap

    # второй способ R-R-B-B
    # количество цветов без ошибок
    color_map_levels = system_dim ** kneadings_len

    # d принимает целые значения на отрезке [0; 2**q - 1]
    # дальше идёт обработка каналов до и после середины интервала
    d_vals = np.arange(color_map_levels, dtype=np.int32)
    midpoint = (color_map_levels - 1) / 2.0

    red = np.zeros(color_map_levels)
    blue = np.zeros(color_map_levels)

    # первый полуинтервал отрезка -> в красный канал, синий = 0
    d_first = d_vals < midpoint
    d_first_range_max = np.max(d_vals[d_first])
    if d_first_range_max == 0:
        red[d_first] = 0.0
    else:
        red[d_first] = d_vals[d_first] / d_first_range_max

    # вторая половина отрезка -> в синий канал, красный = 0
    d_second = d_vals >= midpoint
    d_second_vals = d_vals[d_second]
    d_second_min = np.min(d_second_vals)
    d_second_max = np.max(d_second_vals)

    d_second_range_max = d_second_max - d_second_min
    if d_second_range_max == 0:
        blue[d_second] = 0.0
    else:
        blue[d_second] = (d_second_vals - d_second_min) / d_second_range_max

    # зелёный канал принимает случайные значения
    np.random.seed(7)
    green = np.random.random(color_map_levels) * 0.6 + 0.2

    RGB = np.column_stack((red, green, blue))
    custom_cmap = colors.ListedColormap(RGB)

    return custom_cmap


def set_contrast_color_map(system_dim, kneadings_len):
    color_map_levels = system_dim ** kneadings_len
    d_vals = np.arange(color_map_levels, dtype=np.int32)

    base_colors = np.array([
        [0., 0., 1.],  # 0: blue
        [1., 0., 0.],  # 1: red
        [1., 0., 1.],  # 2: magenta
        [1., 1., 0.]   # 3: yellow
    ])

    rgb = np.zeros((color_map_levels, 3))
    temp_vals = d_vals.copy()

    weight = 0.5
    total_weight = 0.0
    decay = 0.6  # takes values from (0, 1)

    # go from the most significant to the least significant symbol (->)
    for _ in range(kneadings_len):
        digit = temp_vals % system_dim
        temp_vals = temp_vals // system_dim

        # mixing
        digit_colors = base_colors[digit]
        rgb += digit_colors * weight

        total_weight += weight
        weight *= decay  # decrease the importance of the next symbol

    # normalize
    # if the weight is <1, the channels are never filled fully
    # otherwise, if >=1 they are overfilled
    rgb = rgb / total_weight

    # add random green noise
    # np.random.seed(7)
    # noise_coeff = np.random.random(color_map_levels) * 0.8
    # rgb[:, 1] += noise_coeff
    # rgb[:, 1] /= np.max(rgb[:, 1])

    green = np.zeros(color_map_levels)
    for i in range(color_map_levels):
        # to make the adjacent kneadings have different colors, use Fibonacci Hashing
        green[i] = (i * 0.618033988749895) % 1.0
    # green = green * 0.6  # + 0.2
    rgb[:, 1] += green
    rgb[:, 1] /= np.max(rgb[:, 1])

    # rgb_check = rgb.reshape(-1, 3)
    # for i in range(color_map_levels - 1):
    #     if np.all(np.abs(rgb_check[i] - rgb_check[i + 1]) < 0.01):
    #         print(f"There are similiar colors {rgb_check[i]} and {rgb_check[i+1]}")

    return colors.ListedColormap(rgb)


def set_segmented_color_map(system_dim, kneadings_len):
    color_map_levels = system_dim ** kneadings_len
    cmap_base = plt.get_cmap('turbo')
    rgb = np.zeros((color_map_levels, 3))

    for i in range(color_map_levels):
        # to make the adjacent kneadings have different colors, use Fibonacci Hashing
        hue = (i * 0.618033988749895) % 1.0
        rgb[i] = cmap_base(hue)[:3]

    return colors.ListedColormap(rgb)


def make_set_color_map(kneadings_len):
    def set_color_map():
        return set_contrast_color_map(4, kneadings_len)
    return set_color_map


kneadings_color_maps = {
    'binary_contrast': set_binary_contrast_color_map,
    'contrast': set_contrast_color_map,
    'segmented': set_segmented_color_map,
    None: set_contrast_color_map,
}


##### Auxiliary functions for mode maps #####

def set_mode_map_size(param_x_count, param_y_count):
    size_x = param_x_count
    size_y = param_y_count
    max_size = 10.

    if size_x > size_y:
        size_y *= max_size / size_x
        size_x = max_size
    else:
        size_x *= max_size / size_y
        size_y = max_size

    return size_x, size_y


def prepare_mode_map(params_x, params_y, param_x_caption, param_y_caption, plot_settings):
    """Auxiliary: Customizes the parameter grid and axes design"""
    mpl.rcParams.update(plot_settings)

    unique_params_x = np.unique(params_x)
    unique_params_y = np.unique(params_y)
    param_x_count = len(unique_params_x)
    param_y_count = len(unique_params_y)

    # fig_size = set_mode_map_size(param_x_count, param_y_count)
    # fig = plt.figure(figsize=fig_size)
    fig = plt.figure()
    ax = plt.gca()

    plt.xlabel(f'${param_x_caption}$')
    plt.ylabel(f'${param_y_caption}$')
    # plt.xlim(unique_params_x.min(), unique_params_x.max())
    # plt.ylim(unique_params_y.min(), unique_params_y.max())

    plt.tick_params(axis='x')
    plt.tick_params(axis='y')
    plt.locator_params(axis='x', nbins=5)
    plt.locator_params(axis='y', nbins=5)

    ax.set_aspect('equal')

    return fig, ax, unique_params_x, unique_params_y, param_x_count, param_y_count


def plot_grid_with_errors(x, y, grid_matrix, cmap, **kwargs):
    """Auxilary: Plots colorful regular data and monochrome error data"""
    special_mask = grid_matrix < 0
    normal_mask = grid_matrix >= 0
    mesh = None

    if np.any(normal_mask):
        mesh = plt.pcolormesh(
            x, y,
            np.ma.masked_where(special_mask, grid_matrix),
            cmap=cmap,
            shading='nearest',
            rasterized=True,
            **kwargs
        )

    if np.any(special_mask):
        min_val = -1.0
        max_val = -0.1
        negative_normalized = (grid_matrix[special_mask] - min_val) / (max_val - min_val)

        gradient_data = np.full_like(grid_matrix, np.nan)
        gradient_data[special_mask] = negative_normalized

        plt.pcolormesh(
            x, y,
            gradient_data,
            cmap='gray',
            shading='nearest',
            vmin=0, vmax=1,
            rasterized=True
        )

    return mesh


##### Mode map plotting functions for different tasks #####

def plot_mode_map(kneadings_data, set_color_map, param_x_caption, param_y_caption, plot_settings):
    """Строит карту режимов на основе таблицы данных нидингов"""
    idxs_x, idxs_y, params_x, params_y, kneadings = kneadings_data

    fig, ax, unique_params_x, unique_params_y, param_x_count, param_y_count = prepare_mode_map(
        params_x, params_y, param_x_caption, param_y_caption, plot_settings
    )

    grid_matrix = np.full((param_y_count, param_x_count), -1.1)
    grid_matrix[idxs_y, idxs_x] = kneadings

    plot_grid_with_errors(unique_params_x, unique_params_y, grid_matrix,
                          cmap=set_color_map(), vmin=0, vmax=1)

    return fig, ax


def plot_regularity_data(regularity_data, param_x_caption, param_y_caption, plot_settings):
    idxs_x, idxs_y, params_x, params_y, regularity_set = regularity_data

    fig, ax, unique_x, unique_y, nx, ny = prepare_mode_map(
        params_x, params_y, param_x_caption, param_y_caption, plot_settings
    )

    grid_matrix = np.full((ny, nx), -1.1)
    grid_matrix[idxs_y, idxs_x] = regularity_set

    custom_cmap = colors.ListedColormap(['black'])
    custom_cmap.set_over('white')

    plot_grid_with_errors(unique_x, unique_y, grid_matrix,
                          cmap=custom_cmap, vmin=-1e-6, vmax=1e-6)

    # legend
    legend_patches = [
        mpatches.Patch(color='white', label='Regular'),
        mpatches.Patch(color='black', label='Irregular'),
        # mpatches.Patch(color='gray', label='Error'),
    ]
    plt.legend(
        handles=legend_patches,
        title="Regularity",
        loc='upper left',
        bbox_to_anchor=(1.05, 1),
        borderaxespad=0.
    )

    return fig, ax


def plot_complexity_data(complexity_data, param_x_caption, param_y_caption, plot_settings):
    idxs_x, idxs_y, params_x, params_y, complexity_set = complexity_data

    fig, ax, unique_x, unique_y, nx, ny = prepare_mode_map(
        params_x, params_y, param_x_caption, param_y_caption, plot_settings
    )

    grid_matrix = np.full((ny, nx), -1.1)
    grid_matrix[idxs_y, idxs_x] = complexity_set

    custom_cmap = plt.get_cmap('gist_rainbow').copy()
    norm = colors.Normalize(vmin=1.0, vmax=4.0)
    grayscale_cmap = plt.get_cmap('gray').copy()
    grayscale_norm = colors.Normalize(vmin=-1.0, vmax=0.0)

    plot_grid_with_errors(unique_x, unique_y, grid_matrix,
                          cmap=custom_cmap, vmin=1.0, vmax=4.0)

    # legend
    legend_vals = np.unique([val for val in complexity_set if val > 0]).astype(int)
    legend_patches = [
        *[mpatches.Patch(color=custom_cmap(norm(p)), label=f'{p}') for p in legend_vals]
    ]
    legend = ax.legend(
        handles=legend_patches,
        title="Complexity",
        loc='upper left',
        bbox_to_anchor=(1.05, 1),
        borderaxespad=0.
    )
    # ax.add_artist(legend)

    # error legend
    # error_legend_vals = np.unique([val for val in complexity_set if val < 0])
    # error_val_to_descr = {info['val'] / 100.0: info['descr'] for info in errors.values()}
    # error_legend_patches = [
    #     *[mpatches.Patch(color=grayscale_cmap(grayscale_norm(p)), label=f'{error_val_to_descr[p]}')
    #       for p in error_legend_vals]
    # ]
    # plt.legend(
    #     handles=error_legend_patches,
    #     title="Errors",
    #     loc='lower left',
    #     bbox_to_anchor=(1.05, 0),
    #     borderaxespad=0.
    # )

    return fig, ax


def plot_charset_data(charset_data, param_x_caption, param_y_caption, plot_settings):
    idxs_x, idxs_y, params_x, params_y, charsets = charset_data

    fig, ax, unique_params_x, unique_params_y, param_x_count, param_y_count = prepare_mode_map(
        params_x, params_y, param_x_caption, param_y_caption, plot_settings
    )

    symm_grid = np.zeros((param_y_count, param_x_count, 3))

    for ix, iy, cs in zip(idxs_x, idxs_y, charsets):
        color = CHARSETS_TO_COLOR[cs]
        symm_grid[iy, ix] = colors.to_rgb(color)

    plt.pcolormesh(unique_params_x, unique_params_y, symm_grid, shading='nearest', rasterized=True)

    # legend
    legend_patches = [
        # mpatches.Patch(color='white', label='No init'),
        mpatches.Patch(color='red', label='T1'),
        mpatches.Patch(color='yellow', label='T2'),
        mpatches.Patch(color='green', label='T0')
    ]
    ax.legend(
        handles=legend_patches,
        title="Supports\nsymmetry type",
        loc='upper left',
        bbox_to_anchor=(1.05, 1),
        borderaxespad=0.
    )

    return fig, ax


def plot_periodicity_data(periodicity_data, param_x_caption, param_y_caption, plot_settings):
    idxs_x, idxs_y, params_x, params_y, period_set = periodicity_data

    fig, ax, unique_x, unique_y, nx, ny = prepare_mode_map(
        params_x, params_y, param_x_caption, param_y_caption, plot_settings
    )

    grid_matrix = np.full((ny, nx), -1.0)
    grid_matrix[idxs_y, idxs_x] = period_set
    # plot_data = np.ma.masked_where(grid_matrix < 0, grid_matrix)

    unique_periods = np.unique([int(val) for val in period_set if val > 0])
    if len(unique_periods) > 0:
        min_period = int(unique_periods.min())
        max_period = int(unique_periods.max())
    else:
        min_period, max_period = 1, 1

    custom_cmap = plt.get_cmap('gist_rainbow').copy()
    custom_cmap.set_under('black')
    # custom_cmap.set_bad('gray')

    vmin = 1.0
    vmax = float(max(max_period, 2))
    norm = colors.Normalize(vmin=vmin, vmax=vmax)

    mesh = plot_grid_with_errors(unique_x, unique_y, grid_matrix,
                                 cmap=custom_cmap, norm=norm)

    # legend
    cbar = fig.colorbar(mesh, fraction=0.046, pad=0.04)
    cbar.set_label('Period length', rotation=270, labelpad=15)

    # legend_patches = [
    #     mpatches.Patch(color='black', label='Irregular'),
    #     mpatches.Patch(color='gray', label='Error')
    # ]
    #
    # plt.legend(
    #     handles=legend_patches,
    #     title="Other",
    #     loc='upper left',
    #     bbox_to_anchor=(1.35, 1),
    #     borderaxespad=0.
    # )

    return fig, ax


def plot_detectives_data(detectives_data, proximitiesRule, param_x_caption, param_y_caption, plot_settings):
    idxs_x, idxs_y, params_x, params_y, detectives_outputs = detectives_data

    fig, ax, unique_params_x, unique_params_y, param_x_count, param_y_count = prepare_mode_map(
        params_x, params_y, param_x_caption, param_y_caption, plot_settings
    )

    detectives_arrays = np.reshape(detectives_outputs, (-1, 4))
    # classify detectives_outputs
    symmTypes = []
    for do in detectives_arrays:
        err, *dists = do
        if err != 1.0:
            symmTypes.append(err)
        else:
            symmTypes.append(proximitiesRule(dists))

    symmTypeColored = [colors.to_rgb(SYMMETRY_TYPES_TO_COLOR[st]) for st in symmTypes]

    symmColors = np.array(symmTypeColored)
    symmGrid = np.reshape(symmColors, (param_y_count, param_x_count, 3))

    plt.pcolormesh(unique_params_x, unique_params_y, symmGrid)

    # legend
    legend_patches = [
        # mpatches.Patch(color='white', label='No init'),
        # mpatches.Patch(color='lightgray', label='Equilibrium'),
        mpatches.Patch(color='red', label='T1'),
        mpatches.Patch(color='yellow', label='T2'),
        mpatches.Patch(color='green', label='T0')
    ]
    plt.legend(
        handles=legend_patches,
        title="Symmetry type",
        loc='upper left',
        bbox_to_anchor=(1.05, 1),
        borderaxespad=0.
    )

    return fig, ax
