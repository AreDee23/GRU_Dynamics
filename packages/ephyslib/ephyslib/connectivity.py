import os
import sys
from os import path

import joblib
import numpy as np
from skimage.measure import label
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import (
    GridSearchCV,
)
from sklearn.pipeline import Pipeline
from tqdm import tqdm


def select_data_for_inter_area_fit(
    Xarea1, Xarea2, t_area1, t_area2, time, feature_expansion=None, enable_gpu=False
):
    X = Xarea1 if t_area1 < t_area2 else Xarea2
    Y = Xarea2 if t_area1 < t_area2 else Xarea1
    tpredict = t_area1 if t_area1 < t_area2 else t_area2
    ttarget = t_area2 if t_area1 < t_area2 else t_area1

    # select time points.
    Xpredict = X[..., np.isin(time, tpredict)].mean(axis=-1)
    Ypredict = Y[..., np.isin(time, tpredict)].mean(axis=-1)

    # allow for adding nonlinear features, e.g. polynomial expansion
    # since we assume that inter-area communication may
    # be nonlinear, we only expand the features from the source array
    if feature_expansion is not None:
        Xpredict = feature_expansion(Xpredict)

    Ytarget = Y[..., np.isin(time, ttarget)].mean(axis=-1)
    Xsecond = np.concatenate((Xpredict, Ypredict), axis=1)

    return Xpredict, Ypredict, Ytarget, Xsecond, tpredict, ttarget


def fit_inter_area_model_ridgecv(
    Xarea1,
    Xarea2,
    t_area1,
    t_area2,
    time,
    model_class=RidgeCV,
    grid={"alpha": np.logspace(-1, 3, 10), "fit_intercept": True},
    cv=None,
    pipeline_steps=[],
    groups=None,
    cfg_grid_search=dict(),
    verbose=False,
    feature_expansion=None,
    enable_gpu=False,  # ignored, signature compatibility only
):
    """
    Fit a regression between two sets of data:
        Xarea1, Xarea2: numpy arrays containing two different areas' data. Shapes are trial x channel x time
        t_area1, t_area2: timepoints to fit for each area.
        time: array of time points in the data
        model: regression model object to fit the data, sklearn compatible
        grid: parameter grid
        cv: crossvalidation object
        pipeline_steps: optional steps that form a pipeline. will be chained before the model
                        parameters can be accessed with step_i__paramname
                        the model can be accessed with regressor__paramname
        groups: optional groups for crossvalidator

    THIS IS A SPECIAL CASE OF fit_inter_area_model.
    It uses the RidgeCV class, which has built in crossvalidation and allows for tuning of a separate alpha
    parameter for each target variable.
    This function will ignore the model_class and cv arguments and will raise an error if they are specified.

    """

    assert model_class == RidgeCV, (
        "this function is a special implementation for RidgeCV classifiers. Use fit_inter_area_model for other model variants"
    )

    assert "fit_intercept" in grid.keys(), (
        "for compatibility of this function's signature, the fit_intercept parameter must be specified as part of the grid dict."
    )

    assert len(pipeline_steps) == 0, (
        "this function does not currently support pipeline models. For general use see fit_inter_area_model()"
    )

    # select time points for both areas
    Xpredict, Ypredict, Ytarget, Xsecond, tpredict, ttarget = (
        select_data_for_inter_area_fit(
            Xarea1, Xarea2, t_area1, t_area2, time, feature_expansion=feature_expansion
        )
    )

    if verbose:
        print(
            f">>> fitting data: {Xpredict.shape} ({tpredict}ms) -> {Ytarget.shape} ({ttarget}ms)"
        )
        print(">>> parameter grid")
        print(grid)

    train_folds = []
    test_folds = []
    estimators_inter = []
    estimators_recurrent = []

    per_electrode_r2s_recurrent = []
    per_electrode_r2s_inter = []

    for train_idx, test_idx in cv.split(Ytarget, groups=groups):
        # create model instance
        ridge_full = RidgeCV(
            fit_intercept=grid["fit_intercept"],
            alphas=grid["alpha"],
            alpha_per_target=True,
        )
        ridge_recur = RidgeCV(
            fit_intercept=grid["fit_intercept"],
            alphas=grid["alpha"],
            alpha_per_target=True,
        )

        # fit on train split
        if verbose:
            print(">>> fitting recurrent model")

        ridge_recur.fit(Ypredict[train_idx], Ytarget[train_idx])
        recur_alphas = ridge_recur.alpha_

        if verbose:
            print(">>> fitting full model")

        ridge_full.fit(Xsecond[train_idx], Ytarget[train_idx])
        full_alphas = ridge_full.alpha_

        estimators_recurrent.append(ridge_recur)
        estimators_inter.append(ridge_full)

        train_folds.append(train_idx)
        test_folds.append(test_idx)

        ypred_recur = ridge_recur.predict(Ypredict[test_idx])
        ypred_inter = ridge_full.predict(Xsecond[test_idx])

        r2_recur = r2_score(Ytarget[test_idx], ypred_recur, multioutput="raw_values")
        r2_inter = r2_score(Ytarget[test_idx], ypred_inter, multioutput="raw_values")

        per_electrode_r2s_recurrent.append(r2_recur)
        per_electrode_r2s_inter.append(r2_inter)

    # aggregate results
    results = {
        "per_electrode_r2s_recurrent": np.array(per_electrode_r2s_recurrent),
        "per_electrode_r2s_inter": np.array(per_electrode_r2s_inter),
        "train_folds": train_folds,
        "test_folds": test_folds,
    }

    best_fit_params = {
        "recurrent_model": {
            "fit_intercept": grid["fit_intercept"],
            "alpha": recur_alphas,
        },
        "interarea_model": {
            "fit_intercept": grid["fit_intercept"],
            "alpha": full_alphas,
        },
    }

    estimators = {"recurrent": estimators_recurrent, "inter_area": estimators_inter}

    return results, best_fit_params, estimators


def fit_inter_area_model_ridgecv_old(
    Xarea1,
    Xarea2,
    t_area1,
    t_area2,
    time,
    model_class=RidgeCV,
    grid={"alpha": np.logspace(-1, 3, 10), "fit_intercept": True},
    cv=None,
    pipeline_steps=[],
    groups=None,
    cfg_grid_search=dict(),
    verbose=False,
    feature_expansion=None,
    enable_gpu=False,  # ignored, signature compatibility only
):
    """
    Fit a regression between two sets of data:
        Xarea1, Xarea2: numpy arrays containing two different areas' data. Shapes are trial x channel x time
        t_area1, t_area2: timepoints to fit for each area.
        time: array of time points in the data
        model: regression model object to fit the data, sklearn compatible
        grid: parameter grid
        cv: crossvalidation object
        pipeline_steps: optional steps that form a pipeline. will be chained before the model
                        parameters can be accessed with step_i__paramname
                        the model can be accessed with regressor__paramname
        groups: optional groups for crossvalidator

    THIS IS A SPECIAL CASE OF fit_inter_area_model.
    It uses the RidgeCV class, which has built in crossvalidation and allows for tuning of a separate alpha
    parameter for each target variable.
    This function will ignore the model_class and cv arguments and will raise an error if they are specified.

    """

    assert model_class == RidgeCV, (
        "this function is a special implementation for RidgeCV classifiers. Use fit_inter_area_model for other model variants"
    )

    assert "fit_intercept" in grid.keys(), (
        "for compatibility of this function's signature, the fit_intercept parameter must be specified as part of the grid dict."
    )

    assert len(pipeline_steps) == 0, (
        "this function does not currently support pipeline models. For general use see fit_inter_area_model()"
    )

    # select time points for both areas
    Xpredict, Ypredict, Ytarget, Xsecond, tpredict, ttarget = (
        select_data_for_inter_area_fit(
            Xarea1, Xarea2, t_area1, t_area2, time, feature_expansion=feature_expansion
        )
    )

    # create model instance
    model = RidgeCV(
        fit_intercept=grid["fit_intercept"], alphas=grid["alpha"], alpha_per_target=True
    )

    if verbose:
        print(
            f">>> fitting data: {Xpredict.shape} ({tpredict}ms) -> {Ytarget.shape} ({ttarget}ms)"
        )
        print(">>> model:")
        print(model)
        print(">>> parameter grid")
        print(grid)
        print(
            f">>> fit self recurrent model Y ({Ytarget.shape}) -> Y ({Ytarget.shape})"
        )

    if verbose:
        print(">>> fitting recurrent model")

    model.fit(Ypredict, Ytarget)
    recur_alphas = model.alpha_

    if verbose:
        print(">>> fitting full model")

    model.fit(Xsecond, Ytarget)
    full_alphas = model.alpha_

    if verbose:
        print(">>> crossvalidate the final models")

    train_folds = []
    test_folds = []
    estimators_inter = []
    estimators_recurrent = []

    per_electrode_r2s_recurrent = []
    per_electrode_r2s_inter = []

    for train_idx, test_idx in cv.split(Ytarget, groups=groups):
        # instantiate new model object for each fold
        ridge_full = Ridge(alpha=full_alphas, fit_intercept=grid["fit_intercept"])
        ridge_recur = Ridge(alpha=recur_alphas, fit_intercept=grid["fit_intercept"])

        # fit recurrent model
        ridge_recur.fit(Ypredict[train_idx], Ytarget[train_idx])

        # fit inter-area model
        ridge_full.fit(Xsecond[train_idx], Ytarget[train_idx])

        estimators_recurrent.append(ridge_recur)
        estimators_inter.append(ridge_full)

        train_folds.append(train_idx)
        test_folds.append(test_idx)

        ypred_recur = ridge_recur.predict(Ypredict[test_idx])
        ypred_inter = ridge_full.predict(Xsecond[test_idx])

        r2_recur = r2_score(Ytarget[test_idx], ypred_recur, multioutput="raw_values")
        r2_inter = r2_score(Ytarget[test_idx], ypred_inter, multioutput="raw_values")

        per_electrode_r2s_recurrent.append(r2_recur)
        per_electrode_r2s_inter.append(r2_inter)

    # aggregate results
    results = {
        "per_electrode_r2s_recurrent": np.array(per_electrode_r2s_recurrent),
        "per_electrode_r2s_inter": np.array(per_electrode_r2s_inter),
        "train_folds": train_folds,
        "test_folds": test_folds,
    }

    best_fit_params = {
        "recurrent_model": {
            "fit_intercept": grid["fit_intercept"],
            "alpha": recur_alphas,
        },
        "interarea_model": {
            "fit_intercept": grid["fit_intercept"],
            "alpha": full_alphas,
        },
    }

    estimators = {"recurrent": estimators_recurrent, "inter_area": estimators_inter}

    return results, best_fit_params, estimators


def fit_inter_area_model(
    Xarea1,
    Xarea2,
    t_area1,
    t_area2,
    time,
    model_class,
    grid,
    cv,
    pipeline_steps=[],
    groups=None,
    cfg_grid_search=dict(),
    verbose=False,
    feature_expansion=None,
    enable_gpu=False,
):
    """
    Fit a regression between two sets of data:
        Xarea1, Xarea2: numpy arrays containing two different areas' data. Shapes are trial x channel x time
        t_area1, t_area2: timepoints to fit for each area.
        time: array of time points in the data
        model: regression model object to fit the data, sklearn compatible
        grid: parameter grid
        cv: crossvalidation object
        pipeline_steps: optional steps that form a pipeline. will be chained before the model
                        parameters can be accessed with step_i__paramname
                        the model can be accessed with regressor__paramname
        groups: optional groups for crossvalidator
    """

    # select time points for both areas
    Xpredict, Ypredict, Ytarget, Xsecond, tpredict, ttarget = (
        select_data_for_inter_area_fit(
            Xarea1, Xarea2, t_area1, t_area2, time, feature_expansion=feature_expansion
        )
    )

    # create model instance
    if len(pipeline_steps) == 0:
        model = model_class()
    else:
        steps = [(f"step_{i}", step()) for i, step in enumerate(pipeline_steps)]
        steps.append(("regressor", model_class()))
        model = Pipeline(steps)

    if enable_gpu:
        import cupy

        Xsecond = cupy.asarray(Xpredict, dtype=np.float32)
        Ypredict = cupy.asarray(Ypredict, dtype=np.float32)
        Ytarget = cupy.asarray(Ytarget, dtype=np.float32)

    if verbose:
        print(
            f">>> fitting data: {Xpredict.shape} ({tpredict}ms) -> {Ytarget.shape} ({ttarget}ms)"
        )
        print(">>> model:")
        print(model)
        print(">>> parameter grid")
        print(grid)
        print(
            f">>> fit self recurrent model Y ({Ypredict.shape}) -> Y ({Ytarget.shape})"
        )

    grid_search_recurrent = GridSearchCV(
        model, grid, cv=cv, **cfg_grid_search, refit=False
    )
    grid_search_recurrent.fit(Ypredict, Ytarget, groups=groups)

    if verbose:
        print(f">>> best score: {grid_search_recurrent.best_score_}")
        print(f">>> best parameters: {grid_search_recurrent.best_params_}")

    if verbose:
        print(
            f">>> fit inter-area model X + Y ({Xsecond.shape}) -> Y ({Ytarget.shape})"
        )
    grid_search_inter = GridSearchCV(model, grid, cv=cv, **cfg_grid_search, refit=False)
    grid_search_inter.fit(Xsecond, Ytarget, groups=groups)

    if verbose:
        print(f">>> best score: {grid_search_inter.best_score_}")
        print(f">>> best parameters: {grid_search_inter.best_params_}")
        print(
            f">>> score increase (granger): {grid_search_inter.best_score_ - grid_search_recurrent.best_score_}"
        )

    # --- refit and save estimators for all splits
    bestparam_recurrent = grid_search_recurrent.best_params_
    bestparam_inter = grid_search_inter.best_params_

    train_folds = []
    test_folds = []
    estimators_recurrent = []
    estimators_inter = []

    per_electrode_r2s_recurrent = []
    per_electrode_r2s_inter = []

    for train_idx, test_idx in cv.split(Ytarget, groups=groups):
        # fit recurrent model
        model_recurrent = model_class()
        model_recurrent.set_params(**bestparam_recurrent)
        model_recurrent.fit(Ypredict[train_idx], Ytarget[train_idx])
        estimators_recurrent.append(model_recurrent)

        # fit inter-area model
        model_inter = model_class()
        model_inter.set_params(**bestparam_inter)
        model_inter.fit(Xsecond[train_idx], Ytarget[train_idx])
        estimators_inter.append(model_inter)

        train_folds.append(train_idx)
        test_folds.append(test_idx)

        ypred_recur = model_recurrent.predict(Ypredict[test_idx])
        ypred_inter = model_inter.predict(Xsecond[test_idx])

        r2_recur = r2_score(Ytarget[test_idx], ypred_recur, multioutput="raw_values")
        r2_inter = r2_score(Ytarget[test_idx], ypred_inter, multioutput="raw_values")

        # make sure results are on cpu
        if enable_gpu:
            r2_recur = r2_recur.get()
            r2_inter = r2_inter.get()

        per_electrode_r2s_recurrent.append(r2_recur)
        per_electrode_r2s_inter.append(r2_inter)

    # aggregate results
    results = {
        "per_electrode_r2s_recurrent": np.array(per_electrode_r2s_recurrent),
        "per_electrode_r2s_inter": np.array(per_electrode_r2s_inter),
        "train_folds": train_folds,
        "test_folds": test_folds,
    }

    best_fit_params = {
        "recurrent_model": bestparam_recurrent,
        "interarea_model": bestparam_inter,
    }

    estimators = {"recurrent": estimators_recurrent, "inter_area": estimators_inter}

    return results, best_fit_params, estimators


def fit_inter_area_models_over_time(
    time,
    area2_times,
    delays,
    Xarea1,
    Xarea2,
    model_class,
    grid,
    cv,
    pipeline_steps=[],
    groups=None,
    cfg_grid_search_dict=dict(),
    cfg_parallel=dict(),
    verbose=False,
    savedir=".",
    flush_every=100,
    exit_if_exists=True,
    efficient_ridgecv=False,
    feature_expansion=None,
    allow_negative_delays=False,
    enable_gpu=False,
):
    if enable_gpu:
        assert not efficient_ridgecv, "RidgeCV not supported on GPU"
    if not allow_negative_delays:
        assert np.min(delays) > 0, (
            "Set allow_negative_delays = False, but found delays < 1 in delays parameter"
        )

    npotential_combinations = len(area2_times) * len(delays)
    params = []
    for a2t in area2_times:
        for d in delays:
            if (a2t - d) not in time:
                continue
            params.append((a2t, d))

    # make sure savedir exists
    os.makedirs(savedir, exist_ok=True)
    if verbose:
        print(f"saving results to: {savedir}")
        print(f"number of specified models: {npotential_combinations}")
        print(f"number of valid parameter combinations: {len(params)}")
        print("setting up parallel pool with parameters:")
        print(cfg_parallel)

    # write parameters for every row
    np.save(path.join(savedir, "parameters_time_area2_delay.npy"), np.array(params))

    if (
        "return_as" in cfg_parallel
        and cfg_parallel["return_as"] == "generator_unordered"
    ):
        print(
            "!!! WARNING return_as cannot be 'generator_unordered' for this function. Setting to 'generator'"
        )
        cfg_parallel["return_as"] = "generator"

    pool = joblib.Parallel(**cfg_parallel)

    # special function for RidgeCV - efficient selection of alpha
    if efficient_ridgecv:
        print("***********************************")
        print("INFO: Using special case implementation for RidgeCV")
        fit_func = fit_inter_area_model_ridgecv
    else:
        fit_func = fit_inter_area_model

    # create a list of function - parameter combinations to submit
    joblist = [
        joblib.delayed(fit_func)(
            Xarea1=Xarea1,
            Xarea2=Xarea2,
            t_area1=tx2 - delay,
            t_area2=tx2,
            time=time,
            model_class=model_class,
            pipeline_steps=pipeline_steps,
            grid=grid,
            cv=cv,
            groups=groups,
            cfg_grid_search=cfg_grid_search_dict,
            verbose=verbose > 1,
            feature_expansion=feature_expansion,
            enable_gpu=enable_gpu,
        )
        for tx2, delay in params
    ]

    # create memory mapped arrays to store r2 results
    # --- make sure we know how many results we will produce
    nparams = len(params)
    nsplits = cv.get_n_splits(Xarea1, Xarea2, groups=groups)
    nchann_area1 = Xarea1.shape[1]
    nchann_area2 = Xarea2.shape[1]
    if allow_negative_delays:
        nchann = max(
            nchann_area1, nchann_area2
        )  # signals may have different numbers of channels. Pad to larger size so we can store an array
    else:
        nchann = nchann_area2  # if we are only fitting feedforward models we can be more efficient and avoid empty space
    shape = (nparams, nsplits, nchann)

    # instantiate a memory mapped array for each set of results:
    if exit_if_exists:
        if path.exists(
            path.join(
                savedir,
                f"r2_per_electrode_recurrent_shape_{'x'.join(str(x) for x in shape)}_dtype_float64.npy",
            )
        ):
            print("file already exists. exiting.")
            sys.exit(0)

    r2_results_recurrent = np.memmap(
        path.join(
            savedir,
            f"r2_per_electrode_recurrent_shape_{'x'.join(str(x) for x in shape)}_dtype_float64.npy",
        ),
        dtype=np.float64,
        mode="w+",
        shape=shape,
    )
    r2_results_inter_area = np.memmap(
        path.join(
            savedir,
            f"r2_per_electrode_inter_area_shape_{'x'.join(str(x) for x in shape)}_dtype_float64.npy",
        ),
        dtype=np.float64,
        mode="w+",
        shape=shape,
    )

    # fill with nan
    r2_results_recurrent.fill(np.nan)
    r2_results_inter_area.fill(np.nan)
    r2_results_recurrent.flush()  # make sure nans are written
    r2_results_inter_area.flush()

    if verbose:
        print(f"instantiated two results arrays with shape: {shape}")

    # run everything
    results = pool(joblist)

    # consume results
    for i, (param, res) in tqdm(
        enumerate(zip(params, results)), total=len(params), file=sys.stdout
    ):
        model_res, model_param, model_objs = res
        train_folds = model_res.pop("train_folds")
        test_folds = model_res.pop("test_folds")
        model_and_params = {
            "models": model_objs,
            "params": model_param,
            "folds": {"train_folds": train_folds, "test_folds": test_folds},
        }
        # serialize to disk
        joblib.dump(
            model_and_params,
            path.join(savedir, f"time_area2_{param[0]}_delay_{param[1]}.joblib"),
        )

        r2recurrent = np.array(model_res["per_electrode_r2s_recurrent"])
        r2interarea = np.array(model_res["per_electrode_r2s_inter"])

        # save r2s
        r2_results_recurrent[i, :, : r2recurrent.shape[-1]] = r2recurrent
        r2_results_inter_area[i, :, : r2interarea.shape[-1]] = r2interarea

        if i % flush_every == 0:
            r2_results_recurrent.flush()
            r2_results_inter_area.flush()

    # make sure all results have been written
    r2_results_recurrent.flush()
    r2_results_inter_area.flush()

    return r2_results_recurrent, r2_results_inter_area, np.array(params)


def load_memmap_from_filename(filename, mode="r"):
    # Extract shape and dtype from filename
    base = path.basename(filename)
    shape_str = base.split("shape_")[1].split("_dtype_")[0]
    dtype_str = base.split("dtype_")[1].split(".npy")[0]

    shape = tuple(int(x) for x in shape_str.split("x"))
    dtype = getattr(np, dtype_str)

    return np.memmap(filename, dtype=dtype, mode=mode, shape=shape)


def find_peaks(times, delays, grangers, threshold=0.7, return_array=False):
    """
    find peaks in inter-area fits. This will work best if the chosen times and delays
    for which the model was fit are at regular intervals.

    Given a list of parameters times and delays, and corresponding average performance increase 'grangers',
    constructs a 2d array in which peaks are searched.

    Peaks are determined by thresholding the performance surface at 'threshold' % from the max.
    Peaks are then the maximum index in each connected region.
    """
    # create a matrix
    mat = np.zeros((len(np.unique(delays)), len(np.unique(times))))
    mat.fill(np.nan)

    delaymat = mat.copy()
    timemat = mat.copy()

    delay_to_idx = {x: i for i, x in enumerate(np.sort(np.unique(delays))[::-1])}
    time_to_idx = {x: i for i, x in enumerate(np.sort(np.unique(times)))}

    for t, d, p in zip(times, delays, grangers):
        mat[delay_to_idx[d], time_to_idx[t]] = p
        delaymat[delay_to_idx[d], time_to_idx[t]] = d
        timemat[delay_to_idx[d], time_to_idx[t]] = t

    # get peak regions
    max_perf = np.nanmax(mat)
    mask = mat > threshold * max_perf
    peak_regions = label(mask)
    unique_labels = np.sort(np.unique(peak_regions))

    peak_info = []
    for l in unique_labels[1:]:
        flatidx = np.argmax(mat[peak_regions == l])
        d = int(delaymat[peak_regions == l].flatten()[flatidx])
        t = int(timemat[peak_regions == l].flatten()[flatidx])
        p = float(mat[peak_regions == l].flatten()[flatidx])
        peak_info.append((t, d, p))

    if not return_array:
        return peak_info
    else:
        return peak_info, mat, timemat, delaymat


def check_run_integrity(
    rundir, verbose=False, njoblib=40, remove_success_on_incomplete=False
):
    if verbose:
        print(rundir)
    # get chunks
    chunks = [f for f in os.listdir(rundir) if f.startswith("chunk")]
    nchunks = len(chunks)
    if verbose:
        print(f"found {nchunks} chunks.")
    good_chunks = 0
    complete_chunks = 0
    bads = []
    incompletes = []
    for chunk in chunks:
        chunkdir = path.join(rundir, chunk)
        files = os.listdir(path.join(chunkdir))
        if "success" in files:
            good_chunks += 1
        else:
            bads.append(chunk)
        jobfiles = [f for f in files if f.endswith(".joblib")]
        if len(jobfiles) == njoblib:
            complete_chunks += 1
        else:
            incompletes.append(chunk)

        if remove_success_on_incomplete:
            if ("success" in files) and not len(jobfiles) == njoblib:
                successpath = path.join(rundir, chunk, "success")
                os.remove(successpath)

    if verbose:
        print(f"{good_chunks}/{nchunks} are complete.")
    return (good_chunks == nchunks), (complete_chunks == nchunks), bads, incompletes
