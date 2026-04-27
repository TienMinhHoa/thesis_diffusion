from ast import arg
from train import PreDiffSEVIRPLModule
from lightning.pytorch import Trainer
import os
import sys
import matplotlib.pyplot as plt
from lightning.pytorch import Trainer
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.guided_ldm_dataset import LdmModule
from argparse import ArgumentParser
arg_parser = ArgumentParser()
arg_parser.add_argument('--save_path', type=str, default="/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/8_channel_x0")
arg_parser.add_argument('--ckpt_path', type=str, default="/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/8_channel_x0/checkpoints/439.ckpt")
arg_parser.add_argument('--size', type=int, default=480)
arg_parser.add_argument('--predict_save', type=str, default="/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/Guided/test2")
args = arg_parser.parse_args()
device = "cuda"
save_path = args.save_path
ckpt_path = args.ckpt_path
size = args.size
predict_save = args.predict_save
os.makedirs(predict_save,exist_ok=True)
dm = LdmModule(
                train_path="/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                val_path="/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                test_path="/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                seq_len=12,
                bs = 2,
                preload = False,
                size = size
                )
dataloader = dm.test_dataloader()
pl_module = PreDiffSEVIRPLModule(
    total_num_steps=1000,
    save_dir=save_path,
    oc_file=os.path.join(save_path,"cfg.yaml"),
    test_phase=True,
    predict_save = args.predict_save,
    )
trainer_kwargs = pl_module.set_trainer_kwargs(
    devices=[0,1,2,3],
    num_nodes=1,
)
trainer = Trainer(**trainer_kwargs)
trainer.predict(model=pl_module,
            ckpt_path=ckpt_path,
                dataloaders=dataloader,
                weights_only=False)