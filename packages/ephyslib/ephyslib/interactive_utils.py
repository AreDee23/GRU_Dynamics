import numpy as np


def show_struct(data_dict, indent=0):
    """Print a dictionary structure recursively, showing the shape of any arrays or lists.

    Useful for printing nested datastructures such as dictionaries containing
    numpy arrays.

    This function will recursively print the structure of the nested dict.
    If a leaf is encountered that has a len or shape the function will try to print
    the shape. Otherwise it will print the object.

    Parameters
    ----------
    data_dict : dict
        Dictionary to visualize
    indent : int, optional
        Indentation level for recursive display, by default 0
    """
    keys = list(data_dict.keys())
    for key in keys:
        # is the value a dictionary?
        if isinstance(data_dict[key], dict):
            print("  " * indent + str(key) + ":")  # try to cast the key to a string
            show_struct(data_dict[key], indent + 1)
        else:
            # print leaf
            # we check if it is a list or numpy array, in which case we print the shape
            # otherwise we print the value
            # check list
            if isinstance(data_dict[key], list) or isinstance(data_dict[key], tuple):
                print("  " * indent + key + ":", f"({len(data_dict[key])},)")
            elif isinstance(data_dict[key], np.ndarray):
                print("  " * indent + key + ":", data_dict[key].shape)
            else:
                print("  " * indent + key + ":", data_dict[key])
