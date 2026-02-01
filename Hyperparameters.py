parameters = {
    # Architecture search parameters
    "max_conv_blocks": 4,
    "max_convs_per_block": 3,
    "max_fully_blocks": 2,
    # Layer options
    "conv": {
        "kernelSize": [3, 5, 7],  
        "kernelCount": [32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256],
        "padding": ["SAME"],
        "stride": [1],
        "activation": ['relu', 'elu', 'leaky_relu', 'swish'],
        "dropoutRate": [0.0, 0.1, 0.2, 0.3, 0.5],
    },
    "batch_norm": {
         "activation": ['relu', 'elu', 'leaky_relu', 'swish'],
    },
    "pool": {
        "kernelSize": [2, 3],
        "stride": [2],
        "poolType": ["MAX", "AVG"],
        "dropoutRate": [0.2, 0.25, 0.3, 0.35, 0.4, 0.5],
    },
    "strive": {
        "kernelSize": [3, 5, 7],  
        "kernelCount": [32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256],
        "padding": ["SAME"],
        "stride": [2],
        "activation": ['relu', 'elu', 'leaky_relu', 'swish'],
        "dropoutRate": [0.1, 0.2, 0.3, 0.4, 0.5],
    },
    "fullyConnected": {
        "unitCount": [128, 192, 256, 384, 512, 768, 1024],
        "dropoutRate": [0.3, 0.4, 0.5, 0.6, 0.7],
        "activation": ['relu', 'elu', 'leaky_relu', 'swish'],
    },
    # These are not even used in the first place
    "learningProcess": {
        "optimizer": "adamw",
        "learningRate": 0.001,
        "activation": ['relu', 'elu', 'leaky_relu', 'swish'],
        "batchSize": 128,
    },
    "seedNumber": 42,
    "num_classes": 10
}
