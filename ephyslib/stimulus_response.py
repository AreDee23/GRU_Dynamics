import numpy as np


def compute_stimulus_responses(X, y, stimuli, groups=None):
    """
    computes the stimulus response for a set of stimuli

    ARGS:
        X           - a numpy array. The first axis has to be trials
        y           - a vector of length X.shape[0] with trial indices
        stimuli     - a list of stimuli for which to compute responses
    """
    assert X.shape[0] == len(y), "X and y must have the same length"
    assert len(stimuli) == len(np.unique(stimuli)), (
        "stimuli must be a list of unique elements"
    )
    if groups is not None:
        assert len(y) == len(groups), (
            "groups and y must have the same length if groups are provided"
        )

    stim_groups = []
    stim_responses = np.zeros((len(stimuli), *(X.shape[1:])))
    for i, stim in enumerate(stimuli):
        stim_responses[i] = np.mean(X[y == stim], axis=0)
        if groups is not None:
            groups_for_stim = groups[y == stim]
            unique_groups_in_stim = np.unique(groups_for_stim)
            assert len(unique_groups_in_stim) == 1, (
                "this function will return erroneous groups if repeats of the same stimulus are assigned to different groups"
            )
            stim_groups.append(unique_groups_in_stim[0])
    if groups is None:
        return stim_responses
    else:
        return stim_responses, np.array(stim_groups)


def compute_noise_covariance(X, im_number):
    """
    computes noise covariance as the covariance matrix (channel by channel)
    over the residuals from stimulus responses
    """
    assert len(X.shape) == 2, "X must have exactly two axes (trials x channels)"
    unique_im = np.sort(np.unique(im_number))
    residuals = np.empty_like(X)

    for i, ui in enumerate(unique_im):
        avg_response = X[im_number == ui].mean(axis=0)
        residuals[im_number == ui] = X[im_number == ui] - avg_response[None, :]

    cov = np.cov(residuals, rowvar=False)
    return cov
