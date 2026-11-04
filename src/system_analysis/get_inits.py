import numpy as np
import multiprocessing as mp
from functools import partial

import lib.eq_finder.systems_fun as sf
from src.system_analysis.find_equilibrium import find_equilibrium_by_guess


def continue_equilibrium(rhs, jac, get_params, set_params, param_to_index, param_x_name, param_y_name, start_eq_coords,
                         up_n, down_n, left_n, right_n, up_step, down_step, left_step, right_step):
    """Продолжает состояние равновесия по сетке параметров"""
    print(f"Continuing equilibrium starting from {start_eq_coords}")
    rows = up_n + down_n + 1
    cols = left_n + right_n + 1
    grid = [[None for _ in range(cols)] for _ in range(rows)]

    # начало координат слева снизу
    # обработка стартовой точки
    start_row, start_col = down_n, left_n
    start_eq_obj = sf.getEquilibriumInfo(start_eq_coords, jac)
    grid[down_n][left_n] = start_eq_obj

    # список всех возможных смещений
    deltas = []
    for dj in range(-down_n, up_n + 1):
        for di in range(-left_n, right_n + 1):
            if (di, dj) == (0, 0):
                continue
            deltas.append((di, dj))

    # сортируем по удалению от центра (сначала ближайшие точки)
    deltas.sort(key=lambda delta: abs(delta[0]) + abs(delta[1]))

    params = get_params()
    param_x = float(params[param_to_index[param_x_name]])
    param_y = float(params[param_to_index[param_y_name]])

    # находим с.р. в каждой точке
    for di, dj in deltas:
        curr_i = start_col + di
        curr_j = start_row + dj

        dx = di * (up_step if di > 0 else down_step)
        dy = dj * (right_step if dj > 0 else left_step)

        curr_param_x = param_x + dx
        curr_param_y = param_y + dy

        set_params({param_x_name: curr_param_x, param_y_name: curr_param_y})

        neighbors = []
        for ni, nj in [(curr_i - 1, curr_j), (curr_i + 1, curr_j),
                       (curr_i, curr_j - 1), (curr_i, curr_j + 1)]:
            if 0 <= ni < cols and 0 <= nj < rows and grid[nj][ni] is not None:
                neighbors.append(grid[nj][ni].coordinates)

        eq_obj = None
        if not neighbors:
            eq_obj = find_equilibrium_by_guess(rhs, jac, initial_guess=start_eq_coords)
        else:
            for guess in neighbors:
                eq_obj = find_equilibrium_by_guess(rhs, jac, initial_guess=guess)
                if eq_obj is not None:
                    break

        if eq_obj is not None:
            grid[curr_j][curr_i] = eq_obj
            # print(
            #     f"Node ({curr_i}, {curr_j}) | Equilibrium {eq_obj.coordinates} was found "
            #     f"with parameters ({curr_param_x:.3f}, {curr_param_y:.3f})")
        # else:
            # print(
            #     f"Node ({curr_i}, {curr_j}) | No equilibrium was found "
            #     f"with parameters ({curr_param_x:.3f}, {curr_param_y:.3f})")

    return grid


def process_grid_cell(delta, rhs, jac, get_params, set_params, param_to_index, param_x_name, param_y_name,
                      up_step, down_step, left_step, right_step, start_row, start_col, rows, cols, grid):
    """Обрабатывает одну ячейку сетки"""
    di, dj = delta

    params = get_params()
    param_x = params[param_to_index[param_x_name]]
    param_y = params[param_to_index[param_y_name]]

    curr_i = start_col + di
    curr_j = start_row + dj

    if not (0 <= curr_i < cols and 0 <= curr_j < rows):
        return (curr_i, curr_j, None)

    dx = di * (up_step if di > 0 else down_step)
    dy = dj * (right_step if dj > 0 else left_step)

    curr_param_x = param_x + dx
    curr_param_y = param_y + dy

    set_params({param_x_name: curr_param_x, param_y_name: curr_param_y})

    neighbors = []
    for ni, nj in [(curr_i - 1, curr_j), (curr_i + 1, curr_j),
                   (curr_i, curr_j - 1), (curr_i, curr_j + 1)]:
        if 0 <= ni < cols and 0 <= nj < rows and grid[nj][ni] is not None:
            neighbors.append(grid[nj][ni].coordinates)

    eq_obj = None
    for guess in neighbors:
        eq_obj = find_equilibrium_by_guess(rhs, jac, initial_guess=guess)
        if eq_obj is not None:
            break

    if eq_obj is not None:
        print(f"Node ({curr_i}, {curr_j}) | Equilibrium {eq_obj.coordinates} was found "
              f"with parameters ({curr_param_x:.3f}, {curr_param_y:.3f})")
        return (curr_i, curr_j, eq_obj)
    else:
        print(f"Node ({curr_i}, {curr_j}) | No equilibrium was found "
              f"with parameters ({curr_param_x:.3f}, {curr_param_y:.3f})")
        return (curr_i, curr_j, None)


def continue_equilibrium_mp(rhs, jac, get_params, set_params, param_to_index, param_x_name, param_y_name, start_eq_coords,
                            up_n, down_n, left_n, right_n, up_step, down_step, left_step, right_step):
    """Продолжает состояние равновесия по сетке параметров.
    Последовательно выполняет каждый слой, параллельно вычисляя все ячейки в слое"""

    rows = up_n + down_n + 1
    cols = left_n + right_n + 1
    grid = [[None for _ in range(cols)] for _ in range(rows)]

    start_row, start_col = down_n, left_n
    start_eq_obj = sf.getEquilibriumInfo(start_eq_coords, jac)
    grid[down_n][left_n] = start_eq_obj

    max_layers = max(up_n + down_n, left_n + right_n)

    # создаем partial функцию с фиксированными аргументами
    process_cell_partial = partial(
        process_grid_cell,
        rhs=rhs, jac=jac, get_params=get_params, set_params=set_params, param_to_index=param_to_index,
        param_x_name=param_x_name, param_y_name=param_y_name,
        up_step=up_step, down_step=down_step, left_step=left_step, right_step=right_step,
        start_row=start_row, start_col=start_col, rows=rows, cols=cols, grid=grid
    )

    pool = mp.Pool(processes=mp.cpu_count())
    for layer in range(1, max_layers + 1):
        deltas = []
        for dj in range(-down_n, up_n + 1):
            for di in range(-left_n, right_n + 1):
                if abs(di) + abs(dj) == layer:
                    curr_i = start_col + di
                    curr_j = start_row + dj
                    if 0 <= curr_i < cols and 0 <= curr_j < rows and grid[curr_j][curr_i] is None:
                        deltas.append((di, dj))

        # параллельно обрабатываем все ячейки текущего слоя
        results = pool.map(process_cell_partial, deltas)

        # обновляем сетку
        for curr_i, curr_j, eq_obj in results:
            if 0 <= curr_i < cols and 0 <= curr_j < rows:
                grid[curr_j][curr_i] = eq_obj

    return grid


def get_eq_type_grid(grid, up_n, down_n, left_n, right_n, eq_type_condition, ps: sf.PrecisionSettings):
    """Составляет сетку с конкретным типом состояния равновесия по сетке всех типов состояний равновесия"""
    print("Filling up equilibrium type grid...")
    eq_type_grid = [[None for _ in range(len(grid[0]))] for _ in range(len(grid))]

    for j in range(up_n + down_n + 1):
        for i in range(left_n + right_n + 1):
            # if grid[j][i] is not None and eq_type_condition(grid[j][i], ps):
            #     eq_type_grid[j][i] = grid[j][i]
            if grid[j][i] is not None:
                if eq_type_condition(grid[j][i], ps):
                    eq_type_grid[j][i] = grid[j][i]
                    # print(f"Layer {i + j * (left_n + right_n + 1)} | {i, j} => Equilibrium")
                # else:
                #     print(f"Layer {i + j * (left_n + right_n + 1)} | {i, j} => "
                #           f"Condition is not met. Equilibrium eigenvalues: {grid[j][i].getEqType(ps)}")
            # else:
            #     print(f"Layer {i + j * (left_n + right_n + 1)} | {i, j} => None")

    return eq_type_grid


def find_inits_for_equilibrium_grid(sf_grid, dim, up_n, down_n, left_n, right_n, sep_finder, ps: sf.PrecisionSettings):
    """Находит начальные условия для сетки седло-фокусов"""
    print("Finding initial conditions...")
    inits = np.empty(dim * (left_n + right_n + 1) * (up_n + down_n + 1))
    nones = []  # массив индексов там, где None. Нужен при обходе нидингов

    for j in range(up_n + down_n + 1):
        for i in range(left_n + right_n + 1):
            index = i + j * (left_n + right_n + 1)

            eq_obj = sf_grid[j][i]
            if eq_obj is not None:
                # определеяем тип и берем сепаратрису в зависти от типа
                # init_pts = sf.getInitPointsOnUnstable1DSeparatrix(eq_obj, sf.pickCirSeparatrix, ps)
                init_pts = sep_finder(eq_obj, sf.pickCirSeparatrix, ps)
                if init_pts:
                    init_pt = init_pts[0]
                    for k in range(dim):
                        inits[index * dim + k] = init_pt[k]
                    # print(f"{index} {init_pt}")
                else:
                    nones.append(index)
                    # print(f"{index} {i, j} None: no initial condition was found for the saddle-focus")
            else:
                nones.append(index)
                # print(f"{index} {i, j} None: no equilibrium object")

    # print(f"\nNones: {nones}")

    return inits, nones


def prepare_inner_sf_set(inner_sf_grid, dim, up_n, down_n, left_n, right_n):
    """Готовит набор координат внутренних седло-фокусов"""
    print("Preparing a set of inner saddle focus...")
    inner_sf_set = np.empty(dim * (left_n + right_n + 1) * (up_n + down_n + 1))
    center_sf_coords = inner_sf_grid[down_n][left_n].coordinates
    nones_count = 0

    for j in range(up_n + down_n + 1):
        for i in range(left_n + right_n + 1):
            index = i + j * (left_n + right_n + 1)

            sf_obj = inner_sf_grid[j][i]
            if sf_obj is not None:
                sf_coords = sf_obj.coordinates
                for k in range(dim):
                    inner_sf_set[index * dim + k] = sf_coords[k]
            else:
                for k in range(dim):
                    inner_sf_set[index * dim + k] = center_sf_coords[k]
                nones_count += 1

    if nones_count > 0:
        print(f"Warning: Inner saddle-focus got lost ({nones_count}). Default poincare section to be used")

    return inner_sf_set


def generate_parameters(start_param_x, start_param_y, up_n, down_n, left_n, right_n,
                        up_step, down_step, left_step, right_step):
    """Генерирует массивы параметров для последующего подсчёта нидингов"""
    print("Generating parameters...")
    start_params_x = np.empty((left_n + right_n + 1) * (up_n + down_n + 1))
    start_params_y = np.empty((left_n + right_n + 1) * (up_n + down_n + 1))

    for j in range(up_n + down_n + 1):
        for i in range(left_n + right_n + 1):
            index = i + j * (left_n + right_n + 1)

            da = (i - left_n) * (right_step if i > left_n else left_step)
            db = (j - down_n) * (up_step if j > down_n else down_step)

            start_params_x[index] = start_param_x + da
            start_params_y[index] = start_param_y + db
            # print(f"param1_{index} {i, j} {start_params_x[index]}")
            # print(f"param2_{index} {i, j} {start_params_y[index]}")

    return start_params_x, start_params_y