import os
import pathlib
from typing import Dict, List, Any
import numpy as np
from PIL import Image

def count_files_with_endswith_tif(path_to_file: str, pos_neg_folders: List[str]) -> Dict[str, int]:
    """
    Counts the number of files ending with '.tif' in specified subfolders.

    Args:
        path_to_file (str): The root directory containing the folders.
        pos_neg_folders (List[str]): List of folder names within the root directory to search.

    Returns:
        Dict[str, int]: A dictionary with folder names as keys and the count of '.tif' files as values.
    """
    count_dict: Dict[str, int] = {}

    for each_folder in pos_neg_folders:
        count = 0
        folder_path = os.path.join(path_to_file, each_folder)

        # Iterate through the items in the folder path
        for path in pathlib.Path(folder_path).iterdir():
            # Check if the item is a file and ends with '.tif'
            if path.is_file() and path.name.endswith(".tif"):
                count += 1

        # Store the count in the dictionary
        count_dict[each_folder] = count

    return count_dict


def list_of_file_endwith_tif(path_to_file: str, pos_neg_folder: str) -> List[str]:
    """
    Generates a list of all files ending with '.tif' in a specified folder.
    Args:
        path_to_file (str): The root directory containing the folder.
        pos_neg_folder (str): The name of the folder within the root directory to search.

    Returns:
        List[str]: A list of filenames that end with '.tif'.
    """
    folder_path = os.path.join(path_to_file, pos_neg_folder)

    # List to store filenames
    tif_files: List[str] = []

    # Iterate through the directory
    for file in os.listdir(folder_path):
        # Check if the file ends with '.tif'
        if file.endswith('.tif'):
            tif_files.append(file)

    return tif_files


def numpy2pil(np_array: np.ndarray) -> Image.Image:
    """
    Convert a HxWx3 numpy array into an RGB Image.

    Args:
        np_array (np.ndarray): The input numpy array of shape (H, W, 3).

    Returns:
        Image.Image: The resulting RGB image.
    """
    # Ensure the input is a HxWx3 numpy array
    assert_msg = 'Input must be a HxWx3 ndarray'
    assert isinstance(np_array, np.ndarray), assert_msg
    assert len(np_array.shape) == 3, assert_msg
    assert np_array.shape[2] == 3, assert_msg

    # Convert numpy array to PIL Image
    img = Image.fromarray(np_array, 'RGB')
    return img
