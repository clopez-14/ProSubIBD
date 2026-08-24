from ibd.config import set_seed, SEED, PROJECT_ROOT

import os
import numpy as np
import pandas as pd

results_dir = PROJECT_ROOT / "outputs" / "model_results"

if __name__ == "__main__":

    for disease in ["CD", "UC"]:
        dir = results_dir / f"ibdome_{disease}"

        # latest 2 directrories - directoryes are timestamps yyyymmdd-HHMM
        latest_dirs = sorted([d for d in os.listdir(dir) if os.path.isdir(dir / d)])[-2:]
        dir1 = dir / latest_dirs[0]
        dir2 = dir / latest_dirs[1]

        print(f"Comparing directories for disease {disease}:")
        print(f"Directory 1: {dir1}")
        print(f"Directory 2: {dir2}")

        dir1_zs = {}
        dir2_zs = {}
        dir1_labels_df = None
        dir2_labels_df = None
        for dir in [dir1, dir2]:
            for file in os.listdir(dir):
                if file.endswith("z.npy"):
                    model_name = file.split("_")[0]
                    zs = np.load(dir / file)
                    if dir == dir1:
                        dir1_zs[model_name] = zs
                    else:
                        dir2_zs[model_name] = zs

                if file == 'model_labels.csv':
                    labels = pd.read_csv(dir / file)
                    if dir == dir1:
                        dir1_labels_df = labels
                    else:
                        dir2_labels_df = labels

        # check keys are the same
        assert set(dir1_zs.keys()) == set(dir2_zs.keys()), "Model names do not match between directories"

        for model_name in dir1_zs.keys():
            zs1 = dir1_zs[model_name]
            zs2 = dir2_zs[model_name]

            # check shapes are the same
            assert zs1.shape == zs2.shape, f"Shapes do not match for model {model_name}: {zs1.shape} vs {zs2.shape}"

            # check values are exactly the same
            if not np.array_equal(zs1, zs2):
                print(f"Values do not match for model {model_name} in disease {disease}")

        # check labels are the same
        if dir1_labels_df is not None and dir2_labels_df is not None:
            assert dir1_labels_df.equals(dir2_labels_df), "Labels do not match between directories"
        elif dir1_labels_df is None and dir2_labels_df is None:
            pass
        else:
            print(f"Labels are missing in one of the directories for disease {disease}")

        # check if the directories are identical
        dir1_files = set(os.listdir(dir1))
        dir2_files = set(os.listdir(dir2))
        if dir1_files != dir2_files:
            print(f"Files do not match between directories for disease {disease}")
            print(f"Files in {dir1}: {dir1_files}")
            print(f"Files in {dir2}: {dir2_files}")

        # for each file with the same name, check if the contents are the same
        for file in dir1_files.intersection(dir2_files):
            file1_path = dir1 / file
            file2_path = dir2 / file

            if os.path.isfile(file1_path) and os.path.isfile(file2_path):
                if not os.path.samefile(file1_path, file2_path):
                    with open(file1_path, 'rb') as f1, open(file2_path, 'rb') as f2:
                        if f1.read() != f2.read():
                            print(f"Contents do not match for file {file} in disease {disease}")

    print("Reproducibility check completed.")