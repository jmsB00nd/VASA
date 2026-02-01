import os
import sys
import logging
from typing import Tuple
import numpy as np
import tensorflow as tf
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from keras.datasets import cifar10

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SEARCH_SPACE = {
    "network_depth": {"conv_blocks": [5, 6], "fully_blocks": [1, 0, 2, 3]},
    "base_values": {
        "initial_filters": [32, 64, 96, 128, 160, 192, 224, 256],
        "initial_units": [128, 256, 512, 1280],
        "kernel_size_base": [3, 5, 7],
    },
    "scaling_factors": {
        "filter_growth": [1.5, 2.0, 2.0],
        "unit_decay": [0.5, 0.75, 1.0],
        "dropout_growth": [1.0, 1.2, 1.5],
    },
    "initial_values": {"initial_dropout": [0.1, 0.2, 0.3], "pool_size_initial": [2, 3]},
    "learning_strategy": {
        "activation": ['relu', 'leaky_relu', 'elu'],
        "learning_rate_base": [1e-3, 1e-3, 1e-3],
        "lr_schedule_type": ['exponential_decay'] * 3,
        "lr_decay_factor": [0.9, 0.9, 0.9],
        "batch_size": [256, 256, 256],
        "optimizer": ['adam'],
    },
    "regularization": {"l2_factor": [0.0, 1e-5, 1e-4, 1e-3], "batch_norm": [True], "residual_connections": [False]},
    "dimensionality_reduction": {"reduction_method": ['pooling', 'strided_conv', 'mixed'], "pool_type": ['MAX', 'AVG'], "reduction_frequency": [1, 2]},
    "constraints": {"min_filters": 16, "min_units": 32, "min_pool_size": 2, "seed": 1158},
}


class CIFAR10Dataset:
    def __init__(self, random_state: int = 226) -> None:
        self.random_state = random_state
        self.number_of_classes = 10
        self.input_shape = (32, 32, 3)

    def load_data(self) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        return (x_train, y_train), (x_test, y_test)

    def stratified_sample(self, X: np.ndarray, y: np.ndarray, sample_frac: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
        X_sampled = []
        y_sampled = []
        for class_label in range(self.number_of_classes):
            indices = np.where(y.flatten() == class_label)[0]
            if len(indices) == 0:
                continue
            n_samples = max(1, int(len(indices) * sample_frac))
            sampled_indices = resample(indices, n_samples=n_samples, replace=False, random_state=self.random_state)
            X_sampled.append(X[sampled_indices])
            y_sampled.append(y[sampled_indices])
        X_sampled = np.vstack(X_sampled)
        y_sampled = np.concatenate(y_sampled)
        return X_sampled, y_sampled

    def prepare_data(self, train_sample_frac: float = 0.75, test_sample_frac: float = 0.9, valid_split: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        (x_train, y_train), (x_test, y_test) = self.load_data()
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        np.random.seed(self.random_state)
        tf.random.set_seed(self.random_state)
        Xtrain, Ytrain = self.stratified_sample(x_train, y_train, sample_frac=train_sample_frac)
        Xtest, Ytest = self.stratified_sample(x_test, y_test, sample_frac=test_sample_frac)
        Ytrain_cat = to_categorical(Ytrain, self.number_of_classes)
        Ytest_cat = to_categorical(Ytest, self.number_of_classes)
        Xtrain, Xvalid, Ytrain_cat, Yvalid_cat = train_test_split(
            Xtrain, Ytrain_cat, test_size=valid_split, random_state=42, stratify=Ytrain
        )
        logger.info("Shape of training features: %s", Xtrain.shape)
        logger.info("Shape of training labels: %s", Ytrain_cat.shape)
        logger.info("Shape of validation features: %s", Xvalid.shape)
        logger.info("Shape of validation labels: %s", Yvalid_cat.shape)
        logger.info("Shape of test features: %s", Xtest.shape)
        logger.info("Shape of test labels: %s", Ytest_cat.shape)
        return Xtrain, Ytrain_cat, Xvalid, Yvalid_cat, Xtest, Ytest_cat


# Execute
def main() -> None:
    dataset = CIFAR10Dataset(random_state=226)
    Xtrain, Ytrain, Xvalid, Yvalid, Xtest, Ytest = dataset.prepare_data(train_sample_frac=1.0, test_sample_frac=1.0, valid_split=0.2)
    learning_rate = 1e-4
    batch_size = 256
    training_params = {
        'x_train': Xtrain,
        'y_train': Ytrain,
        'x_valid': Xvalid,
        'y_valid': Yvalid,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
    }
    try:
        import EntryPoint as vasa
    except Exception as e:
        logger.exception("Failed to import MA module: %s", e)
        sys.exit(1)
    alg = vasa.Runner(**training_params)
    alg.startAlgorithm()


if __name__ == "__main__":
    main()
