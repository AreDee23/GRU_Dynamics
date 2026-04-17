import numpy as np


def compute_rdi_estimates(X, y, s, stim, nestimates, nsamples_to_average, rectify=True):
    '''
    compute rdi for data of a single stimulus

    ARGS:
        X                   - data (trials x channels)
        y                   - label (trials,)
        s                   - session idx (trials,)
        stim                - the stimulus to select
        nestimates          - how often to sample
        nsamples_to_average - number of stimuli to average to get the 'target response' for each sample
    '''
    assert nsamples_to_average >= 2, 'need at least two samples to average'
    mask_stim = y == stim
    Xstim = X[mask_stim]
    sstim = s[mask_stim]
    sessions = np.sort(np.unique(s))

    rdi_estimates = np.empty((len(sessions), len(sessions), nestimates))
    within_estimates = np.empty_like(rdi_estimates)
    between_estimates = np.empty_like(rdi_estimates)

    rdi_estimates.fill(np.nan)
    within_estimates.fill(np.nan)
    between_estimates.fill(np.nan)

    for idx_s1, s1 in enumerate(sessions):
        for idx_s2, s2 in enumerate(sessions):
            try:
                for idx_estimate in range(nestimates):
                    # -- within session estimate
                    # sample n + 1 stim indices for the source session
                    # first n are the target, last is the 'left out' stim
                    all_idx_s1 = np.where(sstim == s1)[0]
                    sample_idx_s1 = np.random.choice(all_idx_s1, size=(nsamples_to_average + 1,), replace=False)
                    avg_s1 = Xstim[sample_idx_s1[:-1]].mean(0)
                    sample_stim_s1 = Xstim[sample_idx_s1[-1]]
                    corr_within = np.corrcoef(avg_s1, sample_stim_s1)[0,1]

                    # -- between session estimate
                    # sample one stimulus from the other session
                    all_idx_s2 = np.where(sstim == s2)[0]
                    sample_idx_s2 = np.random.choice(all_idx_s2)
                    sample_stim_s2 = Xstim[sample_idx_s2]
                    corr_between = np.corrcoef(avg_s1, sample_stim_s2)[0,1]

                    within_estimates[idx_s1, idx_s2, idx_estimate] = corr_within
                    between_estimates[idx_s1, idx_s2, idx_estimate] = corr_between

                    if rectify:
                        corr_within = np.maximum(0, corr_within)
                        corr_between = np.maximum(0, corr_between)
                    if (corr_within + corr_between) == 0:  # this can happen with rectification and will throw a runtime warning
                        estimate = np.nan
                    else:
                        estimate = (corr_within - corr_between) / (corr_within + corr_between)

                    rdi_estimates[idx_s1, idx_s2, idx_estimate] = estimate

            except Exception as error:
                print(f"WARNING: failed to compute RDI for s1 {s1} s2 {s2}")
                print(error)

    return rdi_estimates, within_estimates, between_estimates
