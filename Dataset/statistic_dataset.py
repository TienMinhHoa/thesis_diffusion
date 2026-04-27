from autoencoder_dataset import RadarDataset
from ldm_dataset import LdmDataset
import numpy as np
from tqdm import tqdm

def compute_mean_std(dataset):
    imgs = []
    for i in tqdm(range(len(dataset))):
        imgs.append(dataset[i].squeeze().numpy())
    imgs = np.stack(imgs, axis=0)
    
    # Filter only positive values
    positive_imgs = imgs[imgs > 0]
    
    mean = np.mean(positive_imgs)
    std = np.std(positive_imgs)
    min = np.min(positive_imgs)
    max = np.max(positive_imgs)
    return mean, std, min, max


if __name__ == "__main__":
    train_dataset = LdmDataset("/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/train_path.json", 
                                 preload=False, size=240, seq_length=12)
    mean, std, min, max = compute_mean_std(train_dataset)
    print("Mean:", mean)
    print("Std:", std)
    print("Min:", min)
    print("Max:", max)