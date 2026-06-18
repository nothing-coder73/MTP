import os
import numpy as np
import argparse

def transpose_features_inplace(input_dir):
    for filename in os.listdir(input_dir):
        if filename.endswith('.npy'):
            file_path = os.path.join(input_dir, filename)
            try:
                data = np.load(file_path)
                transposed_data = data.T
                np.save(file_path, transposed_data)
                print(f"Transposed in-place: {filename} | {data.shape} -> {transposed_data.shape}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transpose .npy features in-place")
    parser.add_argument("--input_dir", type=str, required=True, help="Folder containing .npy feature files")
    args = parser.parse_args()

    transpose_features_inplace(args.input_dir)
