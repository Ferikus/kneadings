import numpy as np
import scipy

import lib.eq_finder.systems_fun as sf
import lib.eq_finder.SystOsscills as so

np.set_printoptions(precision=15)


def find_equilibrium_by_guess(rhs, jac, initial_guess, tol=1e-12):
    """Находит состояние равновесия системы для заданных параметров."""
    if initial_guess is None:
        return initial_guess

    initial_guess = np.asarray(initial_guess)

    # Метод HYBR
    result = scipy.optimize.root(
        rhs,
        initial_guess,
        jac=jac,
        method='hybr',
        options={'xtol': tol,     # изменение решения между итерациями
                 'factor': 0.01,  # параметр для начального шага маленький, предотвращает прыжки к другим решениям
                 'maxfev': 1000,  # максимальное число вычислений функции, достаточно для сходимости из близкой точки
                 'diag': None     # без масштабирования для протягивания
        }
    )

    # Метод LM (Левенберг-Марквардт)
    # result = scipy.optimize.root(
    #     rhs,
    #     initial_guess,
    #     jac=jac,
    #     method='lm',
    #     options={'ftol': tol,      # невязка
    #              'xtol': tol,      # изменение решения между итерациями
    #              'gtol': tol,      # градиент
    #              'factor': 0.001,  # параметр для начального шага маленький, предотвращает прыжки к другим решениям
    #              'diag': None,     # без масштабирования для протягивания
    #              'maxiter': 1000}
    # )

    if not result.success:
        return None

    eq_coords = result.x
    eq_obj = sf.getEquilibriumInfo(eq_coords, jac)

    return eq_obj


def correct_equilibrium_coords(rhs, jac, initial_guess, tol=1e-12):
    eq_obj = find_equilibrium_by_guess(rhs, jac, initial_guess, tol)
    if eq_obj is not None:
        inner_sf_np = np.array(eq_obj.coordinates)
        initial_guess_np = np.array(initial_guess)
        if np.linalg.norm(inner_sf_np - initial_guess_np) > 0.5:
            print(f"Warning: Found equilibrium {eq_obj.coordinates}"
                  f"deviated from initial guess {initial_guess} too much.")
        return eq_obj.coordinates
    else:
        # raise ValueError("No equilibrium found")
        print(f"Warning: Couldn't find equilibrium by given guess {initial_guess}. The guess itself will be used.")
        return initial_guess


def find_init_pts(sys):
    """Возвращает начальные условия для седло-фокуса"""
    bounds = [(-0.1, 2 * np.pi + 0.1)] * 2
    borders = [(-1e-15, 2 * np.pi + 1e-15)] * 2

    # первые две функции -- общая система, вторые две -- в которой ищем с.р., дальше функция приведения
    equilibria = sf.findEquilibria(lambda psis: sys.getReducedSystem(psis),
                                   lambda psis: sys.getReducedSystemJac(psis),
                                   lambda psis: sys.getRestriction(psis),
                                   lambda psis: sys.getRestrictionJac(psis),
                                   lambda phi: np.concatenate([[0.], phi]), bounds, borders,
                                   sf.ShgoEqFinder(1000, 1, 1e-10),
                                   sf.STD_PRECISION)

    for eq in equilibria:  # перебираем все с.р., которые были найдены
        if sf.has1DUnstable(eq, sf.STD_PRECISION):
            # start_eq = np.array(eq.coordinates)
            # if sf.is3DSaddleWith1dU(eq, sf.STD_PRECISION):
            #     print(f"Found saddle {start_eq}")
            # elif sf.is3DSaddleFocusWith1dU(eq, sf.STD_PRECISION):
            #     print(f"Found saddle-focus {start_eq}")
            if sf.getInitPointsOnUnstable1DSeparatrix(eq, sf.pickCirSeparatrix, sf.STD_PRECISION):
                init_pt = sf.getInitPointsOnUnstable1DSeparatrix(eq, sf.pickCirSeparatrix, sf.STD_PRECISION)[0]
                # print(f"with starting point {init_pt}")
                # print(f"Eigenvalues: {eq.eigenvalues}")
                return init_pt


if __name__ == "__main__":
    w = 0.0
    a = 0.0
    b = 0.0
    r = 1.0

    start_sys = so.FourBiharmonicPhaseOscillators(w, a, b, r)

    bounds = [(-0.1, 2 * np.pi + 0.1)] * 2
    borders = [(-1e-15, 2 * np.pi + 1e-15)] * 2

    # первые две функции -- общая система, вторые две -- в которой ищем с.р., дальше функция приведения
    equilibria = sf.findEquilibria(lambda psis: start_sys.getReducedSystem(psis),
                                   lambda psis: start_sys.getReducedSystemJac(psis),
                                   lambda psis: start_sys.getRestriction(psis),
                                   lambda psis: start_sys.getRestrictionJac(psis),
                                   lambda phi: np.concatenate([[0.], phi]), bounds, borders,
                                   sf.ShgoEqFinder(1000, 1, 1e-10),
                                   sf.STD_PRECISION)

    for eq in equilibria:  # перебираем все с.р., которые были найдены
        if sf.isInCIR(eq.coordinates):
            eq_type = eq.getEqType(sf.STD_PRECISION)

            if eq_type == [3, 0, 0, 0, 0]:
                eq_type_text = "Node Stable"
            elif eq_type == [0, 0, 3, 0, 0]:
                eq_type_text = "Node Unstable"
            elif eq_type == [2, 0, 1, 0, 0]:
                eq_type_text = "Saddle 1D Unstable"
            elif eq_type == [1, 0, 2, 0, 0]:
                eq_type_text = "Saddle 1D Stable"
            elif eq_type == [3, 0, 0, 1, 0]:
                eq_type_text = "Focus Stable"
            elif eq_type == [0, 0, 3, 0, 1]:
                eq_type_text = "Focus Unstable"
            elif eq_type == [2, 0, 1, 1, 0]:
                eq_type_text = "Saddle Focus 1D Unstable"
            elif eq_type == [1, 0, 2, 0, 1]:
                eq_type_text = "Saddle Focus 1D Stable"

            print(f"Found equilibrium {eq.coordinates}\n"
                  f"with eigenvalues {eq.eigenvalues}\n"
                  f"and eigenvectors {eq.eigvectors}")
            print(f"Type: {eq_type_text}")
            print()
