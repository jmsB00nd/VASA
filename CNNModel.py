import copy
import numpy as np
from Hyperparameters import parameters

import gc
import tensorflow as tf
from tensorflow.keras import mixed_precision, backend as K

import numpy as np
from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, AveragePooling2D, Dropout,
                                     Flatten, Dense, LeakyReLU)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import datasets, layers, models, optimizers, callbacks
import numpy as np
import matplotlib.pyplot as plt

if not hasattr(np, "Inf"):
    np.Inf = np.inf

np.random.seed(parameters['seedNumber'])

import random as rnd
from keras import backend as K
from keras import regularizers, optimizers
from keras.layers import Input, Flatten, Dense, Dropout
from keras.models import Model
import ConvolutionLayer as convObject
import PoolingLayer as poolObject
import FullyConnectedLayer as fullyObject
# Core libraries
import numpy as np
import time
import os

# TensorFlow and Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras import optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# Evaluation metrics
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score

# Visualization (optional but useful)
import matplotlib.pyplot as plt
import seaborn as sns
# Constant seed number
rnd.seed(parameters['seedNumber'])

class CNNModel:

    conv = convObject.ConvolutionLayer()
    pool = poolObject.PoolingLayer()
    fully = fullyObject.FullyConnectedLayer()

    # Constants
    MIN_CONV_BLOCK = 2
    MAX_CONV_BLOCK = 4
    MIN_CONV_LAYER = 2
    MAX_CONV_LAYER = 3
    MAX_FULLY_BLOCK = 2
    CHANGE_PARAM_PROB = 0.5
    REMOVE_FULLY_BLOCK_PROB = 0.5
    ADD_FULLY_BLOCK_PROB = 0.5
    ADD_CONV_LAYER_PROB = 0.5
    REMOVE_CONV_LAYER_PROB = 0.5
    NEW_BLOCK_PROB = 0.0625

    # Variables
    input_shape = (32, 32, 3)
    numberOfClasses = 10
    topologyDict = dict()
    modelJSON = dict()
    kerasModel = None
    parameterCount = None
    trainAccuracy = None
    validationAccuracy = None
    objectiveValue = None
    modelActFunction = None # Relu, Elu or Leaky_Relu
    modelSubSamplingMethod = None # Strive or Pooling
    filePath = ""

    def writeFile(self, text, fileName="models.txt"):
        f = open(self.filePath + fileName, "a")
        f.write(text)

    def buildInitSolution(self):

        topology = {
            'Topology': {'#ConvBlock': 4, '#FullyBlock': 1, 'outputLayer': True, 'activation': 'relu'},

            'CONV_BLOCK_1': {
                '#Conv': 2, '#Pool': 1, '#Strive': 0,
                'Conv': {'kernelSize': 3, 'kernelCount': 32, 'padding': 'same', 'stride': 1, 'activation': 'relu'},
                'Pool': {'kernelSize': 2, 'stride': 2, 'poolType': 'MAX', 'dropoutRate': 0.2},
                'Strive': {}
            },

            'CONV_BLOCK_2': {
                '#Conv': 2, '#Pool': 1, '#Strive': 0,
                'Conv': {'kernelSize': 3, 'kernelCount': 64, 'padding': 'same', 'stride': 1, 'activation': 'relu'},
                'Pool': {'kernelSize': 2, 'stride': 2, 'poolType': 'MAX', 'dropoutRate': 0.3},
                'Strive': {}
            },

            'CONV_BLOCK_3': {
                '#Conv': 2, '#Pool': 1, '#Strive': 0,
                'Conv': {'kernelSize': 3, 'kernelCount': 128, 'padding': 'same', 'stride': 1, 'activation': 'relu'},
                'Pool': {'kernelSize': 2, 'stride': 2, 'poolType': 'MAX', 'dropoutRate': 0.4},
                'Strive': {}
            },

            'CONV_BLOCK_4': {
                '#Conv': 2, '#Pool': 1, '#Strive': 0,
                'Conv': {'kernelSize': 3, 'kernelCount': 256, 'padding': 'same', 'stride': 1, 'activation': 'relu'},
                'Pool': {'kernelSize': 2, 'stride': 2, 'poolType': 'MAX', 'dropoutRate': 0.5},
                'Strive': {}
            },

            'FULLY_BLOCK_1': {
                'Fully': {'unitCount': 512, 'dropoutRate': 0.5, 'activation': 'relu'}
            }
        }





        convBlockNo = topology['Topology']['#ConvBlock']
        fullyBlockNo = topology['Topology']['#FullyBlock']
        createdBlockNo = 0

        # Create New Model
        _input = Input(self.input_shape)
        cpy_input = _input

        # Create Convolution Blocks
        for block, attr in topology.items():

            if block == "Topology": continue

            # Create Convolution Blocks
            print(attr)
            if createdBlockNo < convBlockNo:
                for conv_layer in range(attr['#Conv']):
                    _input = self.conv.addManuelConvLayer(**attr['Conv'], _input=_input)
                _input = self.pool.addManuelPoolingLayer(**attr['Pool'], _input=_input)

            # Create Fully Connected Layers
            else:
                # Create Flatten Layer
                if createdBlockNo + 1 == convBlockNo + 1:
                    _input = Flatten()(_input)
                _input = self.fully.addManuelFullyConnectedLayer(**attr['Fully'], _input=_input)

            # Increase Block No
            createdBlockNo = createdBlockNo + 1

        # Create Softmax Layer
        output = Dense(self.numberOfClasses, activation='softmax')(_input)

        # Build Model
        model = Model(inputs = cpy_input, outputs = output)

        self.topologyDict = topology
        self.kerasModel = model

        # Free Memory
        del model
        return topology

    def buildConvolutionBlock(self, _input, currentBlock, prevBlock, blockNo, striveOrPool):

        currentSubSamplingMethod = 'Pool'
        if currentBlock['#Pool'] == 0:
            currentSubSamplingMethod = 'Strive'

        # Add Conv. Layer up to Number of Convolution Layer in That Convolution Block
        for i in range(int(currentBlock['#Conv'])):
            _input = self.conv.addManuelConvLayer(_input=_input, **currentBlock['Conv'])

        methods = {"Pool_Rnd": self.pool.addRandomPoolingLayer,
                "Pool_Fix": self.pool.addManuelPoolingLayer,
                "Strive_Rnd": self.conv.addRandomStriveConvLayer,
                "Strive_Fix": self.conv.addManuelStriveConLayer}

        if len(currentBlock[striveOrPool]) != 0:
            if striveOrPool == 'Pool':
                raw = currentBlock['Pool']
                allowed = {k: raw[k] for k in ('kernelSize','stride','poolType','dropoutRate')}
                _input = methods['Pool_Fix'](_input=_input, **allowed)
            else:
                # Strive path remains untouched
                currentBlock['Strive']['kernelCount'] = currentBlock['Conv']['kernelCount']
                currentBlock['Strive']['activation'] = self.modelActFunction
                _input = methods['Strive_Fix'](
                    _input=_input,
                    **currentBlock['Strive']
                )
        else:
            currentBlock[striveOrPool], _input = methods[striveOrPool + "_Rnd"](currentBlock,
                                                                            prevBlock, blockNo, _input)

        # Clean Topology Dictionary
        cleanDictKey = 'Pool'
        if striveOrPool == 'Pool':
            cleanDictKey = 'Strive'
        currentBlock[cleanDictKey] = dict()
        currentBlock['#' + cleanDictKey] = 0
        currentBlock['#' + striveOrPool] = 1

        return currentBlock, _input

    def buildFullyBlock(self, _input, currentBlock, prevBlock, blockNo):

        _input = self.fully.addManuelFullyConnectedLayer(_input=_input, **currentBlock['Fully'])

        return currentBlock, _input

    def buildCNN(self, initSolTopology):
        # Log Variable
        log = ""

        self.topologyDict = initSolTopology
        # Determine Model Common Functions
        print(self.topologyDict)
        self.modelActFunction = self.topologyDict['Topology']['activation']
        self.modelSubSamplingMethod = rnd.choice(['Strive', 'Pool'])

        createNewConvBlock = False
        removeFullyBlocks = False

        # Set Current Solution (S) Topology to New Solution (S')

        print()
        convBlockCount = int(self.topologyDict['Topology']['#ConvBlock'])
        fullyBlockCount = int(self.topologyDict['Topology']['#FullyBlock'])

        # Decide whether to use Fully Connected Blocks or not.
        if fullyBlockCount != 0 and rnd.uniform(0, 1) > self.REMOVE_FULLY_BLOCK_PROB:
            for i in range(1, fullyBlockCount + 1):
                del self.topologyDict['FULLY_BLOCK_' + str(i)]

            fullyBlockCount = 0
            removeFullyBlocks = True
            self.topologyDict['Topology']['#FullyBlock'] = fullyBlockCount

        # Create Model
        _input = Input(self.input_shape)
        cpy_input = _input

        # Create Convolution Blocks
        for block_no in range(1, convBlockCount + 1):
            prevBlock = dict()
            if block_no != 1:
                prevBlock = self.topologyDict['CONV_BLOCK_' + str(block_no - 1)]
            currentBlock = self.topologyDict['CONV_BLOCK_' + str(block_no)]
            self.topologyDict['CONV_BLOCK_' + str(block_no)], _input = self.buildConvolutionBlock(_input, currentBlock, prevBlock, block_no, self.modelSubSamplingMethod)
            # Append Log Result
            log = log + "Conv_Block_" + str(block_no) + "\n"
            log = log + str(self.topologyDict['CONV_BLOCK_' + str(block_no)]) + "\n" + ("-" * 50) + "\n"


        # Flatten Layer
        _input = tf.keras.layers.GlobalAveragePooling2D()(_input)

        # Create Fully Connected Blocks
        for block_no in range(1, fullyBlockCount + 1):
            prevBlock = dict()
            if block_no != 1:
                prevBlock = self.topologyDict['FULLY_BLOCK_' + str(block_no - 1)]
            currentBlock = self.topologyDict['FULLY_BLOCK_' + str(block_no)]
            self.topologyDict['FULLY_BLOCK_' + str(block_no)], _input = self.buildFullyBlock(_input, currentBlock, prevBlock, block_no)
            # Append Log Result
            log = log + "Fully_Block_" + str(block_no) + "\n"
            log = log + str(self.topologyDict['FULLY_BLOCK_' + str(block_no)]) + "\n" + ("-" * 50) + "\n"

        # Generalization
        if fullyBlockCount == 0:
            _input = Dropout(rate=0.5)(_input)

        # Create Softmax Layer
        output = Dense(self.numberOfClasses, activation='softmax')(_input)

        # Build Model
        model = Model(inputs = cpy_input, outputs = output)

        self.kerasModel = model
        self.parameterCount = model.count_params()
        self.writeFile(text=log)

        self.modelJSON = model.to_json()
        # Free Memory
        del model
        
    def trainModel(self, x_train, y_train, x_valid, y_valid, batch_size, learning_rate, modelNo,
                max_epochs=5, patience=170, min_delta=0.001):

        # ============ MEMORY MANAGEMENT SETUP ============

        # 1. Clear any existing session and reset state
        K.clear_session()
        tf.keras.backend.clear_session()

        # 2. Force garbage collection before starting
        gc.collect()

        # 3. Reset GPU memory (if available)
        gpus = tf.config.experimental.list_physical_devices('GPU')

        # ============ SPEED OPTIMIZATION TECHNIQUES ============

        # 1. Enable Mixed Precision Training (up to 2x speedup)
        policy = mixed_precision.Policy('mixed_float16')
        mixed_precision.set_global_policy(policy)

        # 2. Enable XLA (Accelerated Linear Algebra) compilation
        tf.config.optimizer.set_jit(True)

        # 3. Additional TensorFlow optimizations
        tf.config.run_functions_eagerly(False)

        # 4. Optimize data pipeline WITHOUT caching (to prevent memory accumulation)
        train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
        train_dataset = train_dataset.batch(batch_size)
        train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
        # REMOVED: train_dataset = train_dataset.cache()  # This causes memory accumulation

        valid_dataset = tf.data.Dataset.from_tensor_slices((x_valid, y_valid))
        valid_dataset = valid_dataset.batch(batch_size)
        valid_dataset = valid_dataset.prefetch(tf.data.AUTOTUNE)
        # REMOVED: valid_dataset = valid_dataset.cache()  # This causes memory accumulation

        # 5. Use faster callbacks
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            min_delta=min_delta,
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=learning_rate/100,
            verbose=1
        )

        # Model checkpointing with reduced frequency for speed
        checkpoint_path = f"model_{modelNo}_best_new_new.h5"
        model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            save_freq='epoch',
            verbose=1
        )

        # 6. Use faster optimizer with mixed precision
        if policy.name == 'mixed_float16':
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
            optimizer = mixed_precision.LossScaleOptimizer(optimizer)
        else:
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        # Training time tracking
        start_time = time.time()

        try:
            self.kerasModel.summary()

            # 7. Compile with optimized settings
            self.kerasModel.compile(
                loss='categorical_crossentropy',
                optimizer=optimizer,
                metrics=['accuracy',
                        tf.keras.metrics.Precision(),
                        tf.keras.metrics.Recall()],
                jit_compile=True
            )

            # 8. Use faster training with optimized fit
            history = self.kerasModel.fit(
                train_dataset,
                epochs=max_epochs,
                validation_data=valid_dataset,
                callbacks=[early_stopping, reduce_lr, model_checkpoint],
                verbose=2,
            )

            # Calculate training time
            training_time = time.time() - start_time

            # Handle mixed precision metrics extraction
            if policy.name == 'mixed_float16':
                try:
                    best_epoch = np.argmax(history.history['val_accuracy'])
                    self.trainAccuracy = float(history.history['accuracy'][best_epoch])
                    self.validationAccuracy = float(history.history['val_accuracy'][best_epoch])
                except:
                    self.trainAccuracy = float(history.history['accuracy'][-1])
                    self.validationAccuracy = float(history.history['val_accuracy'][-1])
            else:
                best_epoch = np.argmax(history.history['val_accuracy'])
                self.trainAccuracy = history.history['accuracy'][best_epoch]
                self.validationAccuracy = history.history['val_accuracy'][best_epoch]

            self.objectiveValue = 1 - self.validationAccuracy


            # Record detailed training history
            _history = f"{'*' * 20}\nModel: {modelNo}\n"
            _history += f"Training completed in {training_time:.2f} seconds\n"
            _history += f"Mixed Precision: {policy.name}\n"
            _history += f"XLA Compilation: Enabled\n"
            _history += f"Best epoch: {best_epoch + 1}/{len(history.history['loss'])}\n"

            for epoch in range(len(history.history['loss'])):
                epoch_metrics = {
                    "Epoch": epoch + 1,
                    "tr_loss": float(history.history['loss'][epoch]),
                    "tr_acc": float(history.history['accuracy'][epoch]),
                    "val_loss": float(history.history['val_loss'][epoch]),
                    "val_acc": float(history.history['val_accuracy'][epoch])
                }

                if 'precision' in history.history:
                    epoch_metrics.update({
                        "precision": float(history.history['precision'][epoch]),
                        "val_precision": float(history.history['val_precision'][epoch])
                    })

                if 'recall' in history.history:
                    epoch_metrics.update({
                        "recall": float(history.history['recall'][epoch]),
                        "val_recall": float(history.history['val_recall'][epoch])
                    })

                metrics_line = ", ".join([f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                                        for k, v in epoch_metrics.items()])
                _history += metrics_line + "\n"

            self.writeFile(text=_history, fileName=f'model_{modelNo}_history.txt')

            # Evaluation on validation set with confusion matrix
            y_pred = self.kerasModel.predict(valid_dataset)
            y_pred_classes = np.argmax(y_pred, axis=1)
            y_true_classes = np.argmax(y_valid, axis=1)

            # Calculate confusion matrix
            cm = confusion_matrix(y_true_classes, y_pred_classes)

            # Write comprehensive log
            log = f"Model No: {modelNo}\n"
            log += f"Parameter Count: {self.kerasModel.count_params()}\n"
            log += f"Training Time: {training_time:.2f} seconds\n"
            log += f"Mixed Precision: {policy.name}\n"
            log += f"XLA Compilation: Enabled\n"
            log += f"Train Accuracy: {self.trainAccuracy:.4f}\n"
            log += f"Validation Accuracy: {self.validationAccuracy:.4f}\n"
            log += f"Objective Value: {self.objectiveValue:.4f}\n"

            # Add precision and recall if available
            if 'precision' in history.history:
                log += f"Precision: {float(history.history['val_precision'][best_epoch]):.4f}\n"
            if 'recall' in history.history:
                log += f"Recall: {float(history.history['val_recall'][best_epoch]):.4f}\n"

            # Add F1 score
            if 'precision' in history.history and 'recall' in history.history:
                precision = float(history.history['val_precision'][best_epoch])
                recall = float(history.history['val_recall'][best_epoch])
                f1 = 2 * (precision * recall) / (precision + recall + K.epsilon())
                log += f"F1 Score: {f1:.4f}\n"

            # Add confusion matrix summary
            log += f"\nConfusion Matrix:\n{cm}\n"

            # Per-class precision and recall
            log += "\nPer-class metrics:\n"
            for class_idx in range(10):  # for CIFAR-10's 10 classes
                class_precision = cm[class_idx, class_idx] / (np.sum(cm[:, class_idx]) + K.epsilon())
                class_recall = cm[class_idx, class_idx] / (np.sum(cm[class_idx, :]) + K.epsilon())
                log += f"Class {class_idx}: Precision={class_precision:.4f}, Recall={class_recall:.4f}\n"

            self.writeFile(text=log, fileName=f'model_{modelNo}_evaluation.txt')

        except Exception as e:
            print(f"Error during training model {modelNo}: {e}")
            raise

        finally:
            # ============ COMPREHENSIVE MEMORY CLEANUP ============

            # 1. Delete datasets explicitly
            del train_dataset, valid_dataset

            # 2. Delete model and optimizer
            if hasattr(self, 'kerasModel') and self.kerasModel is not None:
                del self.kerasModel
                self.kerasModel = None

            # 3. Clear callbacks
            del early_stopping, reduce_lr, model_checkpoint

            # 4. Reset mixed precision policy BEFORE clearing session
            mixed_precision.set_global_policy('float32')

            # 5. Clear all TensorFlow sessions and graphs
            K.clear_session()
            tf.keras.backend.clear_session()

            # 6. Force garbage collection
            gc.collect()

            # 7. Additional GPU memory cleanup
            if gpus:
                try:
                    # This helps reset GPU memory state
                    tf.config.experimental.reset_memory_stats(gpus[0])
                except:
                    pass

            # 8. Clear any remaining variables
            if 'history' in locals():
                del history
            if 'optimizer' in locals():
                del optimizer
            if 'y_pred' in locals():
                del y_pred, y_pred_classes, y_true_classes
            if 'cm' in locals():
                del cm

            # 9. Final garbage collection
            gc.collect()

    def cleanup_between_models(self):
        """Call this method between model training iterations"""
        # Additional cleanup method to call between models
        K.clear_session()
        tf.keras.backend.clear_session()
        mixed_precision.set_global_policy('float32')
        gc.collect()

        # Reset GPU memory if available
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                tf.config.experimental.reset_memory_stats(gpus[0])
            except:
                pass
