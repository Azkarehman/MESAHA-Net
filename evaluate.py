import argparse
from glob import glob
import os

from model import build_multi_input_unet
from DataGen import DataGenerator
from utils import dice_score, sensitivity, ppv


def main():
    parser = argparse.ArgumentParser(description="Evaluate MESAHA-Net")
    parser.add_argument("--test_dir", required=True, help="Folder with test .npy files")
    parser.add_argument("--weights", default="mesaha_net.weights.h5", help="Trained weights file")
    parser.add_argument("--batch_size", type=int, default=15)
    parser.add_argument("--size", type=int, default=256, help="Input height/width")
    args = parser.parse_args()

    test_paths = sorted(glob(os.path.join(args.test_dir, "*.npy")))
    test_gen = DataGenerator(test_paths, batch_size=args.batch_size,
                             dim=(args.size, args.size), shuffle=False)

    model = build_multi_input_unet(input_shape=(args.size, args.size, 1))
    model.compile(optimizer="adam", loss="binary_crossentropy",
                  metrics=[dice_score, sensitivity, ppv])
    model.load_weights(args.weights)

    results = model.evaluate(test_gen, return_dict=True)
    for name, value in results.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
