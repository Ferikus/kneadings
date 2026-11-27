import os
# needs to appear before `from numba import cuda`
os.environ["NUMBA_ENABLE_CUDASIM"] = "0"
# set to "1" for more debugging, but slower performance
os.environ["NUMBA_CUDA_DEBUGINFO"] = "0"

import math
import numpy as np
from numba import cuda

from src.cuda_sweep.errors import errors

PARAM_TO_INDEX = {
    'w': 0,
    'a': 1,
    'b': 2,
    'r': 3
}

DIM = 4
DIM_REDUCED = DIM - 1
PARAMS_COUNT = 4
MISC_DATA_BLOCK_LEN = DIM_REDUCED

THREADS_PER_BLOCK = 512

INFINITY = 10

KneadingDoNotEndError = errors['KneadingDoNotEndError']['val'] / 100.0
InfinityError = errors['InfinityError']['val'] / 100.0
InEquilibriumError = errors['InEquilibriumError']['val'] / 100.0
NoInitFoundError = errors['NoInitFoundError']['val'] / 100.0


##### System #####

@cuda.jit(device=True)
def full_rhs(params, phis, dphis):
    """Calculates the right-hand side of the full system"""
    w, a, b, r = params
    for i in range(4):
        dphis[i] = w
        for j in range(4):
            dphis[i] += 0.25 * (-math.sin(phis[i] - phis[j] + a) + r * math.sin(2 * (phis[i] - phis[j]) + b))


# @cuda.jit(device=True)
# def reduced_rhs(params, psis, dpsis):
#     """Calculates the right-hand side of the reduced system"""
#     phis = cuda.local.array(DIM, dtype=np.float64)
#     dphis = cuda.local.array(DIM, dtype=np.float64)
#     dpsis_temp = cuda.local.array(DIM, dtype=np.float64)
#
#     phis[0] = 0.
#     for i in range(3):
#         phis[i + 1] = psis[i]
#
#     full_rhs(params, phis, dphis)
#
#     for i in range(DIM):
#         dpsis_temp[i] = dphis[i] - dphis[0]
#     for i in range(DIM_REDUCED):
#         dpsis[i] = dpsis_temp[i + 1]


@cuda.jit(device=True)
def reduced_rhs(params, psis, dpsis):
    """Calculates the right-hand side of the reduced system"""
    _, a, b, r = params
    psi0 = psis[0]
    psi1 = psis[1]
    psi2 = psis[2]

    # для dphi0 (без j = 0)
    term0_1 = -math.sin(a - psi0) + r * math.sin(b - 2.0 * psi0)
    term0_2 = -math.sin(a - psi1) + r * math.sin(b - 2.0 * psi1)
    term0_3 = -math.sin(a - psi2) + r * math.sin(b - 2.0 * psi2)
    dphi0 = term0_1 + term0_2 + term0_3

    # для dphi1 (без j = 1)
    term1_0 = -math.sin(a + psi0) + r * math.sin(b + 2.0 * psi0)
    term1_2 = -math.sin(a + psi0 - psi1) + r * math.sin(b + 2.0 * (psi0 - psi1))
    term1_3 = -math.sin(a + psi0 - psi2) + r * math.sin(b + 2.0 * (psi0 - psi2))
    dphi1 = term1_0 + term1_2 + term1_3

    # для dphi2 (без j = 2)
    term2_0 = -math.sin(a + psi1) + r * math.sin(b + 2.0 * psi1)
    term2_1 = -math.sin(a + psi1 - psi0) + r * math.sin(b + 2.0 * (psi1 - psi0))
    term2_3 = -math.sin(a + psi1 - psi2) + r * math.sin(b + 2.0 * (psi1 - psi2))
    dphi2 = term2_0 + term2_1 + term2_3

    # для dphi3 (без j = 3)
    term3_0 = -math.sin(a + psi2) + r * math.sin(b + 2.0 * psi2)
    term3_1 = -math.sin(a + psi2 - psi0) + r * math.sin(b + 2.0 * (psi2 - psi0))
    term3_2 = -math.sin(a + psi2 - psi1) + r * math.sin(b + 2.0 * (psi2 - psi1))
    dphi3 = term3_0 + term3_1 + term3_2

    # считаем разности фаз
    dpsis[0] = 0.25 * (dphi1 - dphi0)
    dpsis[1] = 0.25 * (dphi2 - dphi0)
    dpsis[2] = 0.25 * (dphi3 - dphi0)


@cuda.jit(device=True)
def avg_face_dist_deriv(params, pt):
    """Average distance from the point to the faces of the thetrahedron"""
    x, y, z = pt
    sys_curr = cuda.local.array(DIM_REDUCED, dtype=np.float64)
    reduced_rhs(params, pt, sys_curr)
    afdd = ((1.0 * x - 0.5 * y) * sys_curr[0] + (-0.5 * x + 1.0 * y - 0.5 * z) * sys_curr[1]
            + (-0.5 * y + 1.0 * z - np.pi) * sys_curr[2])
    return afdd


@cuda.jit(device=True)
def stepper_rk4(params, y_curr, dt):
    """Makes RK-4 step and saves the value in y_curr"""
    k1 = cuda.local.array(DIM_REDUCED, dtype=np.float64)
    k2 = cuda.local.array(DIM_REDUCED, dtype=np.float64)
    k3 = cuda.local.array(DIM_REDUCED, dtype=np.float64)
    k4 = cuda.local.array(DIM_REDUCED, dtype=np.float64)
    y_temp = cuda.local.array(DIM_REDUCED, dtype=np.float64)

    reduced_rhs(params, y_curr, k1)

    for i in range(DIM_REDUCED):
        y_temp[i] = y_curr[i] + k1[i] * dt / 2.0
    reduced_rhs(params, y_temp, k2)

    for i in range(DIM_REDUCED):
        y_temp[i] = y_curr[i] + k2[i] * dt / 2.0
    reduced_rhs(params, y_temp, k3)

    for i in range(DIM_REDUCED):
        y_temp[i] = y_curr[i] + k3[i] * dt
    reduced_rhs(params, y_temp, k4)

    for i in range(DIM_REDUCED):
        y_curr[i] = y_curr[i] + (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) * dt / 6.0


##### Domain number #####

@cuda.jit(device=True)
def det4x4(m, det):
    det[0] = 0.0
    sign = 1.0

    minor = cuda.local.array(9, dtype=np.float64)
    for i in range(9):
        minor[i] = 0.0

    for col in range(4):
        minor_row_idx = 0
        for i in range(1, 4):
            minor_col_idx = 0
            for j in range(4):
                if j != col:
                    minor[minor_row_idx * 3 + minor_col_idx] = m[i * 4 + j]
                    minor_col_idx += 1
            minor_row_idx += 1

        det_minor = (
                minor[0] * (minor[4] * minor[8] - minor[5] * minor[7]) -
                minor[1] * (minor[3] * minor[8] - minor[5] * minor[6]) +
                minor[2] * (minor[3] * minor[7] - minor[4] * minor[6])
        )

        det[0] += sign * m[0 * 4 + col] * det_minor
        sign *= -1.0


@cuda.jit(device=True)
def bary_expansion(pt, bary_coords):
    mat_bary = cuda.local.array(16, dtype=np.float64)
    modified_mat = cuda.local.array(16, dtype=np.float64)
    rhs = cuda.local.array(4, dtype=np.float64)

    pt_w = (0.5*np.pi, np.pi, 1.5*np.pi)

    vec_wo = (-0.5*np.pi, -1.0*np.pi, -1.5*np.pi)
    vec_wa = (-0.5*np.pi, -1.0*np.pi, 0.5*np.pi)
    vec_wb = (-0.5*np.pi, 1.0*np.pi, 0.5*np.pi)
    vec_wc = (1.5*np.pi, 1.0*np.pi, 0.5*np.pi)

    for i in range(3):
        mat_bary[4 * i] = vec_wo[i]
        mat_bary[4 * i + 1] = vec_wa[i]
        mat_bary[4 * i + 2] = vec_wb[i]
        mat_bary[4 * i + 3] = vec_wc[i]

        rhs[i] = pt[i] - pt_w[i]

    mat_bary[12] = 1.; mat_bary[13] = 1.; mat_bary[14] = 1.; mat_bary[15] = 1.
    rhs[3] = 1.

    main_det = cuda.local.array(1, dtype=np.float64)
    det4x4(mat_bary, main_det)

    if abs(main_det[0]) < 1e-12:
        for i in range(4):
            bary_coords[i] = 0.0
        return

    for col in range(4):
        for i in range(16):
            modified_mat[i] = mat_bary[i]
        for row in range(4):
            modified_mat[4 * row + col] = rhs[row]

        coord_det = cuda.local.array(1, dtype=np.float64)
        det4x4(modified_mat, coord_det)
        bary_coords[col] = coord_det[0] / main_det[0]


@cuda.jit(device=True)
def get_min_vector_index(bary_expansion):
    """Returns index that corresponds to the minimal vector of the barycentric expansion
    and the 3 vectors that form a basis of the subtetrahedron that the point is in"""
    min_coord = bary_expansion[0]
    i = 0
    min_vector_index = i
    while i < 4:
        if bary_expansion[i] < min_coord:
            min_coord = bary_expansion[i]
            min_vector_index = i
        i += 1
    return min_vector_index


@cuda.jit(device=True)
def get_domain_num(bary_expansion):
    """Returns the number of domain for a barycentric expansion of a point"""
    min_vector_index = get_min_vector_index(bary_expansion)
    # consider the offset (+ 1) to appoint number zero to the starting thetrahedron
    domain_num = (min_vector_index + 1) % 4
    return domain_num


##### Poincare section #####

@cuda.jit(device=True)
def t(pt, new_pt):
    x, y, z = pt
    new_pt[0] = y - x
    new_pt[1] = z - x
    new_pt[2] = 2 * np.pi - x


@cuda.jit(device=True)
def get_plane_coeffs(pt1, pt2, pt3, coeffs):
    v1 = cuda.local.array(3, dtype=np.float64)
    v2 = cuda.local.array(3, dtype=np.float64)

    for i in range(3):
        v1[i] = pt2[i] - pt1[i]
        v2[i] = pt3[i] - pt2[i]

    x1, y1, z1 = v1
    x2, y2, z2 = v2

    coeffs[0] = y1 * z2 - z1 * y2  # a
    coeffs[1] = -(x1 * z2 - z1 * x2)  # b
    coeffs[2] = x1 * y2 - y1 * x2  # c
    coeffs[3] = -coeffs[0] * pt1[0] - coeffs[1] * pt1[1] - coeffs[2] * pt1[2]  # d


@cuda.jit(device=True)
def set_default_poincare_section_coeffs(domain_num, coeffs):
    if domain_num == 1:
        coeffs[0] = -0.242406134831431
        coeffs[1] = 1.04187071692464
        coeffs[2] = -0.242406134831431
        coeffs[3] = -1.75005072553774
    elif domain_num == 2:
        coeffs[0] = 1.04187071692464
        coeffs[1] = -0.242406134831432
        coeffs[2] = -0.557058447261778
        coeffs[3] = 1.75005072553774
    elif domain_num == 3:
        coeffs[0] = -0.242406134831432
        coeffs[1] = -0.557058447261777
        coeffs[2] = -0.242406134831432
        coeffs[3] = 3.27313339028078
    elif domain_num == 0:
        coeffs[0] = -0.557058447261779
        coeffs[1] = -0.242406134831431
        coeffs[2] = 1.04187071692464
        coeffs[3] = -3.27313339028078


@cuda.jit(device=True)
def set_inner_sf_poincare_section_coeffs(domain_num, inner_sf, coeffs):
    pt1 = cuda.local.array(3, dtype=np.float64)  # pt_w
    pt2 = cuda.local.array(3, dtype=np.float64)  # (pt_b + pt_c) / 2
    inner_sf_temp = cuda.local.array(3, dtype=np.float64)

    pt1[0] = 0.5*np.pi; pt1[1] = 1.0*np.pi; pt1[2] = 1.5*np.pi

    if domain_num == 1:
        pt2[0] = 0.0; pt2[1] = 1.0*np.pi; pt2[2] = 2.0*np.pi
    elif domain_num == 2:
        pt2[0] = 1.0*np.pi; pt2[1] = 2.0*np.pi; pt2[2] = 2.0*np.pi
    elif domain_num == 3:
        pt2[0] = 1.0*np.pi; pt2[1] = 1.0*np.pi; pt2[2] = 1.0*np.pi
    elif domain_num == 0:
        pt2[0] = 0.0; pt2[1] = 0.0; pt2[2] = 1.0*np.pi

    for i in range(3):
        inner_sf_temp[i] = inner_sf[i]
    for i in range(domain_num):
        # для выполнения этого кода данный на вход inner_sf должен находиться в 0 подтетраэдре!
        # учтено в init_kneadings_fbpo
        t(inner_sf_temp, inner_sf_temp)

    get_plane_coeffs(pt1, pt2, inner_sf_temp, coeffs)

    if domain_num % 2 == 0:
        for i in range(4):
            coeffs[i] = -coeffs[i]


@cuda.jit(device=True)
def set_poincare_section_coeffs(domain_num, inner_sf, coeffs):
    set_inner_sf_poincare_section_coeffs(domain_num, inner_sf, coeffs)


@cuda.jit(device=True)
def plane_func(pt, plane_coeffs):
    x, y, z = pt
    a, b, c, d = plane_coeffs
    return a*x + b*y + c*z + d


###### Sweep components: events, evaluator, integrator, sweep ######

@cuda.jit(device=True)
def event_cross_plane(params, state_prev, state_curr, inner_sf):
    bary_prev = cuda.local.array(DIM, dtype=np.float64)
    bary_curr = cuda.local.array(DIM, dtype=np.float64)
    coeffs_prev = cuda.local.array(DIM, dtype=np.float64)
    coeffs_curr = cuda.local.array(DIM, dtype=np.float64)

    bary_expansion(state_prev, bary_prev)
    domain_prev = get_domain_num(bary_prev)
    set_poincare_section_coeffs(domain_prev, inner_sf, coeffs_prev)
    # set_default_poincare_section_coeffs(domain_prev, coeffs_prev)
    plane_val_prev = plane_func(state_prev, coeffs_prev)

    bary_expansion(state_curr, bary_curr)
    domain_curr = get_domain_num(bary_curr)
    set_poincare_section_coeffs(domain_curr, inner_sf, coeffs_curr)
    # set_default_poincare_section_coeffs(domain_curr, coeffs_curr)
    plane_val_curr = plane_func(state_curr, coeffs_curr)

    evt_happened = False
    if domain_prev == domain_curr:
        if plane_val_prev < 0 < plane_val_curr:
            evt_happened = True

    return evt_happened


@cuda.jit(device=True)
def event_avg_face_dist_deriv_max(params, state_prev, state_curr):
    deriv_prev = avg_face_dist_deriv(params, state_prev)
    deriv_curr = avg_face_dist_deriv(params, state_curr)
    return deriv_curr < 0 < deriv_prev


@cuda.jit(device=True)
def kneading_evaluator(state_curr, kneading_index, kneadings_end, kneadings_weighted_sum):
    curr_bary = cuda.local.array(DIM, dtype=np.float64)
    bary_expansion(state_curr, curr_bary)
    curr_domain = get_domain_num(curr_bary)
    return kneadings_weighted_sum + curr_domain * 1 / (4.0 ** (-kneading_index + kneadings_end + 1))


def make_integrator_rk4(event_condition, kneading_encoder):
    @cuda.jit(device=True)
    def integrator_rk4(y_curr, params, dt, n, stride, kneadings_start, kneadings_end, misc):
        """Calculates kneadings during integration"""
        y_prev = cuda.local.array(DIM_REDUCED, dtype=np.float64)
        rhs = cuda.local.array(DIM_REDUCED, dtype=np.float64)

        for k in range(DIM_REDUCED):
            y_prev[k] = y_curr[k]

        kneading_index = 0
        kneadings_weighted_sum = 0

        for i in range(1, n):

            for j in range(stride):
                stepper_rk4(params, y_curr, dt)

            for j in range(DIM_REDUCED):
                if abs(y_curr[j]) > INFINITY:
                    return InfinityError

            reduced_rhs(params, y_curr, rhs)
            if abs(rhs[0]) < 1e-8 and abs(rhs[1]) < 1e-8 and abs(rhs[2]) < 1e-8:
                return InEquilibriumError

            if event_condition(params, y_prev, y_curr, misc):

                if kneading_index >= kneadings_start:
                    kneadings_weighted_sum = kneading_encoder(y_curr, kneading_index, kneadings_end, kneadings_weighted_sum)

                kneading_index += 1

            if kneading_index > kneadings_end:
                return kneadings_weighted_sum

            for k in range(DIM_REDUCED):
                y_prev[k] = y_curr[k]

        return KneadingDoNotEndError

    return integrator_rk4


def make_sweep_threads(event_condition, kneading_encoder):
    integrator_rk4 = make_integrator_rk4(event_condition, kneading_encoder)
    @cuda.jit
    def sweep_threads(
            kneadings_weighted_sum_set,
            inits,
            nones,
            params_x,
            params_y,
            def_params,
            param_x_idx,
            param_y_idx,
            up_n,
            down_n,
            left_n,
            right_n,
            dt,
            n,
            stride,
            kneadings_start,
            kneadings_end,
            misc_set
    ):
        """CUDA kernel"""
        idx = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        grid_count = (left_n + right_n + 1) * (up_n + down_n + 1)

        if idx < grid_count:

            is_in_nones = False
            for i in range(len(nones)):
                if idx == nones[i]:
                    is_in_nones = True
                    kneadings_weighted_sum_set[idx] = NoInitFoundError
                    break
            if is_in_nones == False:
                init = cuda.local.array(DIM_REDUCED, dtype=np.float64)
                params = cuda.local.array(PARAMS_COUNT, dtype=np.float64)
                misc = cuda.local.array(MISC_DATA_BLOCK_LEN, dtype=np.float64)

                for i in range(DIM_REDUCED):
                    init[i] = inits[idx * DIM_REDUCED + i]

                for i in range(PARAMS_COUNT):
                    params[i] = def_params[i]
                params[param_x_idx] = params_x[idx]
                params[param_y_idx] = params_y[idx]

                if len(misc_set) == MISC_DATA_BLOCK_LEN:
                    for i in range(MISC_DATA_BLOCK_LEN):
                        misc[i] = misc_set[i]
                else:  # elif grid_count == len(misc_set) / MISC_DATA_BLOCK_LEN:
                    for i in range(MISC_DATA_BLOCK_LEN):
                        misc[i] = misc_set[idx * MISC_DATA_BLOCK_LEN + i]

                kneadings_weighted_sum_set[idx] = integrator_rk4(init, params, dt, n, stride, kneadings_start,
                                                                 kneadings_end, misc)

    return sweep_threads


###### General sweep function ######

def sweep(
        inits,
        nones,
        params_x,
        params_y,
        def_params,
        param_to_index,
        param_x_str,
        param_y_str,
        up_n,
        down_n,
        left_n,
        right_n,
        dt,
        n,
        stride,
        kneadings_start,
        kneadings_end,
        misc_set
):
    """Calls CUDA kernel and gets kneadings set back from GPU"""
    total_parameter_space_size = (left_n + right_n + 1) * (up_n + down_n + 1)
    assert len(misc_set) == MISC_DATA_BLOCK_LEN or total_parameter_space_size == len(misc_set) / MISC_DATA_BLOCK_LEN, \
        "Failed to unpack misc"

    kneadings_weighted_sum_set = np.zeros(total_parameter_space_size)
    kneadings_weighted_sum_set_gpu = cuda.device_array(total_parameter_space_size)

    inits_gpu = cuda.to_device(inits)
    nones_gpu = cuda.to_device(nones)
    def_params_gpu = cuda.to_device(def_params)
    params_x_gpu = cuda.to_device(params_x)
    params_y_gpu = cuda.to_device(params_y)
    misc_set_gpu = cuda.to_device(misc_set)

    param_x_idx = param_to_index[param_x_str]
    param_y_idx = param_to_index[param_y_str]

    dim_grid = (total_parameter_space_size + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    dim_block = THREADS_PER_BLOCK

    print(f"Num of blocks per grid:       {dim_grid}")
    print(f"Num of threads per block:     {dim_block}")
    print(f"Total Num of threads running: {dim_grid * dim_block}")
    print(f"Parameters a_count = {left_n + right_n + 1}, b_count = {up_n + down_n + 1}")

    # set up for integrator

    # set 1
    # event_condition = event_avg_face_dist_deriv_max
    # kneading_encoder = kneading_evaluator

    # set 2
    event_condition = event_cross_plane
    kneading_encoder = kneading_evaluator

    # call CUDA kernel
    sweep_threads = make_sweep_threads(event_condition, kneading_encoder)
    sweep_threads[dim_grid, dim_block](  # blocks, threads
        kneadings_weighted_sum_set_gpu,
        inits_gpu,
        nones_gpu,
        params_x_gpu,
        params_y_gpu,
        def_params_gpu,
        param_x_idx,
        param_y_idx,
        up_n,
        down_n,
        left_n,
        right_n,
        dt,
        n,
        stride,
        kneadings_start,
        kneadings_end,
        misc_set_gpu
    )

    kneadings_weighted_sum_set_gpu.copy_to_host(kneadings_weighted_sum_set)

    return kneadings_weighted_sum_set
