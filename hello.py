import numpy as np
import matplotlib.pyplot as plt
import torch

if __name__ == "__main__":
    file_path=r"D:\table_tennis_research\test_code\UpliftingTableTennis\data_path\syntheticdata\final_lose\left_to_right\trajectory_4999\Mext.npy"
    data=np.load(file_path)
    print(data.shape)
    print(data)