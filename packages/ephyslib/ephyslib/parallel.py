from joblib import Parallel, delayed
from tqdm import tqdm
import sys

def execute_loop_maybe_parallel(func, args_iterable, is_parallel=True, progress=False, max_workers=-1):
    if is_parallel:
        res_generator = Parallel(n_jobs=-1, verbose=0, return_as='generator')(delayed(func)(*args) for args in args_iterable)

        if progress:
            res_generator = tqdm(res_generator, file=sys.stdout, total=len(args_iterable))

        # unpack the generator, potentially with a progress bar
        results = [r for r in res_generator]
    else:
        if not progress:
            results = [func(*args) for args in args_iterable]
        else:
            results = [func(*args) for args in tqdm(args_iterable, file=sys.stdout)]

    return results
