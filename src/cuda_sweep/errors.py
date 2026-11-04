# error dictionary: values used in cuda sweeps and descriptions used in plotting mode maps
# values are strictly negative integer. in sweeps /100 if necessary (depends on dtype of result array)

errors = {
    'NoInitFoundError': {
        'val': -80,
        'descr': 'No init'
    },
    'InfinityError': {
        'val': -60,
        'descr': 'Infinity'
    },
    'InEquilibriumError': {
        'val': -20,
        'descr': 'Equilibrium'
    },
    'KneadingsDoNotEndError': {
        'val': -10,
        'descr': 'Undercount'
    }
}
