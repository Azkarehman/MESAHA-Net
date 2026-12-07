import numpy as np
from tensorflow.keras.utils import Sequence


class DataGenerator(Sequence):
    """Keras Sequence that loads MESAHA-Net samples from .npy files.

    Each .npy file must have shape (H, W, 5):
        channel 0 - CT slice
        channel 1 - forward MIP
        channel 2 - backward MIP
        channel 3 - CAD / ROI map
        channel 4 - ground-truth mask
    """

    def __init__(self, paths, to_fit=True, batch_size=15, dim=(256, 256), shuffle=True):
        """
        :param paths: list of .npy file paths
        :param to_fit: True to return (X, y), False to return X only
        :param batch_size: batch size
        :param dim: (height, width) of each sample
        :param shuffle: shuffle samples after every epoch
        """
        self.paths = list(paths)
        self.list_IDs = list(range(len(self.paths)))
        self.to_fit = to_fit
        self.batch_size = batch_size
        self.dim = dim
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        """Number of batches per epoch."""
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        """Generate one batch of data."""
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        list_IDs_temp = [self.list_IDs[k] for k in indexes]
        X, y = self._generate_Xy(list_IDs_temp)
        return (X, y) if self.to_fit else X

    def on_epoch_end(self):
        """Update (and optionally shuffle) indexes after each epoch."""
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def _generate_Xy(self, list_IDs_temp):
        """Load a batch: four model inputs and the target mask."""
        h, w = self.dim
        n = len(list_IDs_temp)
        X1 = np.zeros((n, h, w, 1), dtype=np.float32)  # CT slice
        X2 = np.zeros((n, h, w, 1), dtype=np.float32)  # forward MIP
        X3 = np.zeros((n, h, w, 1), dtype=np.float32)  # backward MIP
        X4 = np.zeros((n, h, w, 1), dtype=np.float32)  # CAD / ROI map
        Y = np.zeros((n, h, w, 1), dtype=np.float32)   # mask

        for i, ID in enumerate(list_IDs_temp):
            img = np.load(self.paths[ID])
            X1[i, :, :, 0] = img[:, :, 0]
            X2[i, :, :, 0] = img[:, :, 1]
            X3[i, :, :, 0] = img[:, :, 2]
            X4[i, :, :, 0] = img[:, :, 3]
            Y[i, :, :, 0] = img[:, :, 4]

        return (X1, X2, X3, X4), Y
