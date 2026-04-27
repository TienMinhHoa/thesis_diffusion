import sys
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.ensemble_dataset import *
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from Model.ensemble.ldm_conv import LDMConvLSTM


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_name", type=str, default="Ensemble")
    parser.add_argument("--save", type=str, default="")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ensemble_type", type=str, default="attention", choices=["attention","cnn_fusion", "unet"])
    args = parser.parse_args()


    net = LDMConvLSTM(
                    name = "test",
                    project = args.project_name,
                    save_dirs = args.save,
                    lr = args.lr,
                    ensemble_type=args.ensemble_type,
                    # phase = "test"
                 )
    
    dm = EnsembleModule(
        train_path = f"/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/train.json",
        val_path = f"/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/val.json",
        test_path = f"/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
        bs = 16,
        
    )
    # test 2 RUS
    # test 0 0 RUS
    trainer = Trainer(**net.set_trainer_kwargs())
    trainer.fit(net, datamodule = dm)
    # trainer.test(net, datamodule = dm)
    
if __name__ == "__main__":
    main()