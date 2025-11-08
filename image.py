import numpy as np

file_path = "F:/FYP/data/training_data-1.npz"  # Change this to any .npz file in your dataset

# Load the .npz file
data = np.load(file_path, allow_pickle=True)

# Print the keys inside the .npz file
print("Keys inside the .npz file:", data.files)

# Display the shapes of stored arrays
for key in data.files:
    print(f"{key}: {data[key].shape}, dtype={data[key].dtype}")
