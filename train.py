import argparse
from glob import glob
import os

from tensorflow.keras.callbacks import ModelCheckpoint

from model import build_multi_input_unet
from DataGen import DataGenerator
from utils import dice_score


def main():
    parser = argparse.ArgumentParser(description="Train MESAHA-Net")
    parser.add_argument("--train_dir", required=True, help="Folder with training .npy files")
    parser.add_argument("--valid_dir", required=True, help="Folder with validation .npy files")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=15)
    parser.add_argument("--size", type=int, default=256, help="Input height/width")
    parser.add_argument("--weights", default="mesaha_net.weights.h5", help="Where to save the best weights")
    args = parser.parse_args()

    train_paths = sorted(glob(os.path.join(args.train_dir, "*.npy")))
    valid_paths = sorted(glob(os.path.join(args.valid_dir, "*.npy")))
    dim = (args.size, args.size)

    train_gen = DataGenerator(train_paths, batch_size=args.batch_size, dim=dim, shuffle=True)
    valid_gen = DataGenerator(valid_paths, batch_size=args.batch_size, dim=dim, shuffle=False)

    model = build_multi_input_unet(input_shape=(args.size, args.size, 1))
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=[dice_score])

    checkpoint = ModelCheckpoint(args.weights, monitor="val_dice_score", mode="max",
                                 save_best_only=True, save_weights_only=True, verbose=1)
    model.fit(train_gen, validation_data=valid_gen, epochs=args.epochs, callbacks=[checkpoint])


if __name__ == "__main__":
    main()
