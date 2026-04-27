import sys
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.ensemble_dataset import *
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from Model.ensemble.ldm_conv import LDMConvLSTM


net = LDMConvLSTM(
                 name = "test",
                    project = "Ensemble",
                    save_dirs = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/ConvLSTM/UNet",
                    # lr = args.lr
                    phase = "test",
                    ensemble_type = "unet"
                 )
    
dm = EnsembleModule(
    train_path = f"/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/train.json",
    val_path = f"/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/val.json",
    test_path = f"/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
    bs = 32,
    
)
trainer_kwargs = net.set_trainer_kwargs(
    devices=[0],
    num_nodes=1,
)
trainer = Trainer(**trainer_kwargs)

dataloader = dm.test_dataloader()
trainer.predict(model=net,
                ckpt_path="/N/scratch/tnn3/TMHOA/precipitation_nowcast/ConvLSTM/UNet/checkpoints/last.ckpt",
                dataloaders=dataloader)
    