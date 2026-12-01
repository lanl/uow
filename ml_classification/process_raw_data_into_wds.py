from PIL import Image
from utils_for_process_raw import (count_files_with_endswith_tif, list_of_file_endwith_tif, numpy2pil)
import os
import rasterio
from rasterio.plot import show
import pkg_resources
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
from rasterio.warp import transform
import xarray as xr
from matplotlib.patches import Circle
import matplotlib.patches as mpatches

import tarfile
import shutil
import json
import random

from typing import List, Tuple, Dict

class imgData(object):
    def __init__(self, path_to_file, seed: int = 2024):

        """
        Initializes the ImgData object, which processes images and their corresponding metadata.

        Args:
            path_to_file (str): The root directory containing the image folders.
        """
        self.seed = seed
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.pos_neg_folders: List[str] = ['neg_wells', 'positive_wells']
        self.path_to_file: str = path_to_file

        # Count the number of .tif files in each folder
        self.num_tif: Dict[str, int] = count_files_with_endswith_tif(self.path_to_file, self.pos_neg_folders)

        # List of .tif files for negative and positive wells
        self.list_neg_tif: List[str] = list_of_file_endwith_tif(self.path_to_file, self.pos_neg_folders[0])
        self.list_pos_tif: List[str] = list_of_file_endwith_tif(self.path_to_file, self.pos_neg_folders[1])

        # DataFrame combining negative and positive well data
        self.neg_df, self.pos_df, self.df_neg_pos = self.__get_df()

        # Total number of .tif files
        self.total_num: int = sum(self.num_tif.values())
        print(self.total_num)

        # Alternate way to calculate total .tif files from lists just to compare
        self.total_num_tif: int = len(self.list_neg_tif) + len(self.list_pos_tif)
        print(self.total_num_tif, len(self.list_neg_tif), len(self.list_pos_tif))



        # Split by state
        self.neg_train_indices, self.neg_val_indices, self.neg_test_indices \
        = self.split_indices_by_state(self.neg_df)

        self.pos_train_indices, self.pos_val_indices, self.pos_test_indices \
        = self.split_indices_by_state(self.pos_df)

        print(len(self.neg_train_indices), len(self.neg_val_indices), len(self.neg_test_indices))
        print(len(self.pos_train_indices), len(self.pos_val_indices), len(self.pos_test_indices))

        self.__load_tiff_save_png_combine()

    def __get_df(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Loads and returns the DataFrames for negative and positive wells,
        as well as the combined DataFrame. Ensures that the 'tileName' column
        matches the filenames in list_neg_tif for negative samples and list_pos_tif for positive samples
        after removing the prefix and suffix. Also processes duplicates by averaging numeric columns
        when 'tileName' and 'state' are the same, and keeping the first value for non-numeric columns.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: A tuple containing
            the negative wells DataFrame, positive wells DataFrame, and combined DataFrame.
        """
        neg_df: pd.DataFrame = pd.read_pickle(os.path.join("ground_truth", "negative_df.pkl"))
        pos_df: pd.DataFrame = pd.read_pickle(os.path.join("ground_truth", "positive_df.pkl"))

        # Define the prefixes for negative and positive samples
        neg_prefix = "negwell_"
        pos_prefix = "well_"
        suffix = ".tif"

        # Extract the core part of filenames (without prefix and suffix) for comparison
        neg_filenames = [
            os.path.splitext(os.path.basename(f))[0].replace(neg_prefix, "")
            for f in self.list_neg_tif
        ]
        pos_filenames = [
            os.path.splitext(os.path.basename(f))[0].replace(pos_prefix, "")
            for f in self.list_pos_tif
        ]

        # Filter neg_df to ensure 'tileName' matches an entry in the processed neg_filenames
        neg_df['tileName_processed'] = neg_df['tileName'].str.replace(neg_prefix, "")
        neg_df_filtered = neg_df[neg_df['tileName_processed'].isin(neg_filenames)]

        # Filter pos_df to ensure 'tileName' matches an entry in the processed pos_filenames
        pos_df['tileName_processed'] = pos_df['tileName'].str.replace(pos_prefix, "")
        pos_df_filtered = pos_df[pos_df['tileName_processed'].isin(pos_filenames)]

        # Remove rows where 'tileName' is missing
        neg_df_filtered = neg_df_filtered.dropna(subset=['tileName'])
        pos_df_filtered = pos_df_filtered.dropna(subset=['tileName'])

        # Process duplicates in neg_df
        neg_df_processed = self.process_duplicates(neg_df_filtered)

        # Process duplicates in pos_df
        pos_df_processed = self.process_duplicates(pos_df_filtered)

        # Drop the temporary 'tileName_processed' column
        neg_df_processed.drop(columns=['tileName_processed'], inplace=True)
        pos_df_processed.drop(columns=['tileName_processed'], inplace=True)

        # Combine processed negative and positive DataFrames
        com_df: pd.DataFrame = pd.concat([neg_df_processed, pos_df_processed])

        return neg_df_processed, pos_df_processed, com_df

    def __get_state_lat_lon(self, each_tif: str, pos_or_neg: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Retrieves the state, latitude, and longitude corresponding to a given tile filename.

        Args:
            each_tif (str): The filename of the tile (without path).
            pos_or_neg (str): Indicates whether the tile is from a negative ('neg') or positive ('pos') sample.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: The state, latitude, and longitude as numpy arrays.
        """
        # Remove prefix based on whether the sample is negative or positive
        if pos_or_neg == 'neg':
            each_tif = each_tif.replace('negwell_', '')
        elif pos_or_neg == 'pos':
            each_tif = each_tif.replace('well_', '')

        # Remove the '.tif' suffix
        each_tif = each_tif.replace('.tif', '')

        # Retrieve state, latitude, and longitude from the DataFrame
        state_name = self.df_neg_pos[self.df_neg_pos['tileName'] == each_tif]['state'].to_numpy()
        lat = self.df_neg_pos[self.df_neg_pos['tileName'] == each_tif]['latitude'].to_numpy()
        lon = self.df_neg_pos[self.df_neg_pos['tileName'] == each_tif]['longitude'].to_numpy()

        return state_name, lat, lon

    def process_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Processes duplicates in the DataFrame by averaging numeric columns when 'tileName' and 'state'
        are the same, and keeping the first value for non-numeric columns.

        Args:
            df (pd.DataFrame): The DataFrame to process.

        Returns:
            pd.DataFrame: The processed DataFrame with duplicates handled.
        """
        numeric_cols = df.select_dtypes(include=[float, int]).columns

        # Group by 'tileName' and 'state', averaging numeric columns and taking the first value for others
        df_processed = df.groupby(['tileName', 'state'], as_index=False).agg(
            {col: 'mean' if col in numeric_cols else 'first' for col in df.columns}
        )

        return df_processed

    def inspect_com_df(self) -> None:
        """
        Inspects the combined DataFrame (com_df) by displaying its shape, columns,
        and the first few rows of data.

        Returns:
            None
        """
        # Display the shape of the DataFrame
        print("Shape of the combined DataFrame:", self.df_neg_pos.shape)

        # Display the columns of the DataFrame
        print("\nColumns in the combined DataFrame:")
        print(self.df_neg_pos.columns)

        # Display the first few rows of the DataFrame
        print("\nFirst few rows of the combined DataFrame:")
        print(self.df_neg_pos.head())

        # Select a random row index
        random_index = random.randint(0, len(self.df_neg_pos) - 1)

        # Display the full row for the random index
        print(f"\nFull row at random index {random_index}:")
        print(self.df_neg_pos.iloc[random_index])

    def split_indices_by_state(self, df: pd.DataFrame, split_ratio: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Splits indices of the DataFrame into training, validation, and test sets,
        ensuring that 20% of the total samples are allocated proportionally according to the state distribution.

        Args:
            df (pd.DataFrame): The DataFrame to split.
            split_ratio (float): The ratio of the total data to use for validation/testing.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: Arrays of indices for training, validation, and test sets.
        """
        total_samples = len(df)
        total_val_test_samples = int(total_samples * split_ratio)

        val_indices = []
        test_indices = []
        train_indices = []

        # Group by 'state' and calculate the proportionate allocation for each state
        grouped = df.groupby('state')
        for state, group in grouped:
            state_sample_count = len(group)
            state_val_test_num = int(state_sample_count * split_ratio)
            np.random.seed(self.seed)
            # Randomly select indices for validation and test within the state group
            state_choices = np.random.choice(group.index, state_val_test_num, replace=False)
            mid_point = len(state_choices) // 2
            val_indices.extend(state_choices[:mid_point])
            test_indices.extend(state_choices[mid_point:])
            train_indices.extend(group.index.difference(state_choices))

        return np.array(train_indices), np.array(val_indices), np.array(test_indices)

    def __load_tiff_save_png_combine(self) -> None:
        """
        Loads TIFF images, converts them to PNG format, and saves them into training,
        validation, and test sets with corresponding metadata.
        """

        os.makedirs("dataset", exist_ok=True)

        folder_to_save_train = os.path.join("dataset", "uw_train_samples")
        folder_to_save_val = os.path.join("dataset", "uw_val_samples")
        folder_to_save_test = os.path.join("dataset", "uw_test_samples")

        os.makedirs(folder_to_save_train, exist_ok=True)
        os.makedirs(folder_to_save_val, exist_ok=True)
        os.makedirs(folder_to_save_test, exist_ok=True)

        idx_img_name = 0

        # Process negative samples
        for idx_img, each_file in enumerate(self.list_neg_tif):
            path_to_img = os.path.join(self.path_to_file, self.pos_neg_folders[0], each_file)
            state_name, lat, lon = self.__get_state_lat_lon(each_file, 'neg')

            with rasterio.open(path_to_img) as img:
                img_numpy = np.stack((img.read(1), img.read(2), img.read(3)), axis=2)

            img_numpy = img_numpy / np.iinfo(img_numpy.dtype).max
            rgb = Image.fromarray((256 * img_numpy).astype(np.uint8), 'RGB')

            y_values = {
                "ground_truth": 0,
                "state_name": state_name[0],
                "lat": lat[0],
                "lon": lon[0]
            }
            y_values_json = json.dumps(y_values, indent=4)

            # Determine which folder to save in based on the index
            if idx_img in self.neg_val_indices:
                folder = folder_to_save_val
            elif idx_img in self.neg_test_indices:
                folder = folder_to_save_test
            else:
                folder = folder_to_save_train

            # Save the PNG image
            path_to_save_img = os.path.join(folder, f"{idx_img_name}.png")
            rgb.save(path_to_save_img)

            # Save the metadata JSON
            path_to_save_json = os.path.join(folder, f"{idx_img_name}.json")
            with open(path_to_save_json, "w") as outfile:
                outfile.write(y_values_json)

            idx_img_name += 2

            if img_numpy.shape[0] != 512 or img_numpy.shape[1] != 512:
                print(f"Unexpected image shape: {img_numpy.shape}")
                quit()

            #print(f"Processed negative sample: {idx_img}")

        # Reset idx_img_name for positive samples
        idx_img_name = 1

        # Process positive samples
        for idx_img, each_file in enumerate(self.list_pos_tif):
            path_to_img = os.path.join(self.path_to_file, self.pos_neg_folders[1], each_file)
            state_name, lat, lon = self.__get_state_lat_lon(each_file, 'pos')

            with rasterio.open(path_to_img) as img:
                img_numpy = np.stack((img.read(1), img.read(2), img.read(3)), axis=2)

            img_numpy = img_numpy / np.iinfo(img_numpy.dtype).max
            rgb = Image.fromarray((256 * img_numpy).astype(np.uint8), 'RGB')

            y_values = {
                "ground_truth": 1,
                "state_name": state_name[0],
                "lat": lat[0],
                "lon": lon[0]
            }
            y_values_json = json.dumps(y_values, indent=4)

            # Determine which folder to save in based on the index
            if idx_img in self.pos_val_indices:
                folder = folder_to_save_val
            elif idx_img in self.pos_test_indices:
                folder = folder_to_save_test
            else:
                folder = folder_to_save_train

            # Save the PNG image
            path_to_save_img = os.path.join(folder, f"{idx_img_name}.png")
            rgb.save(path_to_save_img)

            # Save the metadata JSON
            path_to_save_json = os.path.join(folder, f"{idx_img_name}.json")
            with open(path_to_save_json, "w") as outfile:
                outfile.write(y_values_json)

            idx_img_name += 2

            if img_numpy.shape[0] != 512 or img_numpy.shape[1] != 512:
                print(f"Unexpected image shape: {img_numpy.shape}")
                quit()

            #print(f"Processed positive sample: {idx_img}")

        # Archive the folders
        self.__archive_folder(folder_to_save_train, "uw_train_samples.tar.gz")
        self.__archive_folder(folder_to_save_val, "uw_val_samples.tar.gz")
        self.__archive_folder(folder_to_save_test, "uw_test_samples.tar.gz")

    def __archive_folder(self, folder_path: str, archive_name: str) -> None:
        tar_name = os.path.join("dataset", archive_name)
        with tarfile.open(tar_name, 'w:gz') as tar:
            tar.add(folder_path)

        print(f"Archived folder {folder_path} to {tar_name}")


def load_data(path_to_file):
    img_data = imgData(path_to_file, seed = 2024)
    return

load_data('/images/')
