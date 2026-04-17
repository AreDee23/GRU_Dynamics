import numpy as np
from sklearn.model_selection import BaseCrossValidator


class ImageStratifiedShuffleSplit(BaseCrossValidator):
    def __init__(self, n_splits=5, random_state=None):
        """
        sklearn compatible crossvalidator. For a dataset with multiple classes with multiple images, for which we have multiple trials
        this crossvalidation scheme picks one image per class at random and chooses all trials for selected images as the test set.
        This ensures that train and test splits sample all available classes, and that each image is exclusively in the train or
        test split (with all its trials).

        labels: class labels to be used by the model. shape nsamples,
        image_ids: enumerates each image within a class (starting at 0 for each class). shape nsamples),
        """
        self.rng = np.random.RandomState(random_state)  # optionally set seed
        self.n_splits = n_splits

    def generate_split(self, labels, image_ids):
        indices = np.arange(len(labels))
        unique_classes = np.unique(labels)
        train_idx = []
        test_idx = []
        for uc in unique_classes:
            class_indices = indices[labels == uc]
            class_im_ids = image_ids[labels == uc]

            # how many unique images are in this class
            unique_ims = np.unique(class_im_ids)
            assert len(unique_ims) > 1, (
                f"cannot split class {uc} because there are less than 2 unique images."
            )
            test_im = self.rng.choice(unique_ims)

            class_test_mask = class_im_ids == test_im
            class_test_indices = class_indices[class_test_mask]
            class_train_indices = class_indices[~class_test_mask]

            train_idx.append(class_train_indices)
            test_idx.append(class_test_indices)
        return np.concatenate(train_idx), np.concatenate(test_idx)

    def split(self, X=None, y=None, groups=None):
        """
        Yields (train_index, test_index) for each split.
        """
        assert y is not None, "y cannot be None"
        assert groups is not None, "groups cannot be None"

        for _ in range(self.n_splits):
            yield self.generate_split(labels=y, image_ids=groups)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


class FixedTrainTestSplits(BaseCrossValidator):
    def __init__(self, train_indices, test_indices):
        """
        sklearn compatible crossvalidator.
        Takes a list of user defined train and test sets
        and repeats them in the same order.
        Performs basic sanity checks to ensure that each split is valid
        (does not have overlapping samples in train and test).
        """
        assert len(train_indices) == len(test_indices), (
            "Different number of train and test splits."
        )
        for train, test in zip(train_indices, test_indices):
            assert len(np.intersect1d(train, test)) == 0, (
                "The same sample occurs in both the train and test set for at least one fold."
            )

        self.n_splits = len(train_indices)
        self.train_indices = train_indices
        self.test_indices = test_indices

    def split(self, X=None, y=None, groups=None):
        """
        Yields (train_index, test_index) for each split.
        """

        for train, test in zip(self.train_indices, self.test_indices):
            yield train, test

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


if __name__ == "__main__":
    labels = np.repeat(np.arange(3), 3)
    ims = np.arange(9) % 3

    print("labels", labels)
    print("ims", ims)

    cv = ImageStratifiedShuffleSplit()
    for train, test in cv.split(None, labels, groups=ims):
        print(
            f"""
            train    {np.isin(np.arange(9), train)}
            test     {np.isin(np.arange(9), test)}
            """
        )
