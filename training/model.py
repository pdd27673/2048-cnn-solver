"""
CNN Model Architecture for 2048 AI

This module defines the Game2048CNN model that implements the neural network
architecture specified in the PRD for learning to play 2048.

The model is built with the Keras *functional* API on purpose. The trained
weights have to end up running in the browser through TensorFlow.js, and
`tfjs.converters.save_keras_model` only understands Sequential and functional
models - a subclassed `keras.Model` cannot be serialised into the tfjs
"layers-model" format, and cannot even be reloaded by `keras.models.load_model`
without importing the defining class. Keeping the graph functional is what makes
`train_cnn.py -> convert_to_tfjs.py -> tf.loadLayersModel()` work end to end.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


# Board encoding constants, shared with game_engine.encode_board_for_cnn and
# with the TypeScript encoder in frontend/src/lib/ai/cnn-model.ts.
BOARD_SIZE = 4
NUM_CHANNELS = 16
INPUT_SHAPE = (BOARD_SIZE, BOARD_SIZE, NUM_CHANNELS)

# Output head names. The frontend looks these up by name, so renaming them here
# means renaming them there too.
VALUE_HEAD = 'value_head'
POLICY_HEAD = 'policy_head'


def _build_architecture(keras_module, layers_module, name, input_shape):
    """
    Build the network against a given Keras implementation.

    Both Keras 3 (for training) and tf_keras / Keras 2 (for TensorFlow.js
    export) expose the same functional API for these layers, so the topology
    lives here once. Keeping a single definition is what guarantees the exported
    graph cannot drift from the trained one.

    Architecture:
    - Input: 4x4x16 (one-hot encoded board)
    - Conv2D(64, 3x3, relu) + padding='same'
    - Conv2D(128, 3x3, relu) + padding='same'
    - Conv2D(256, 3x3, relu) + padding='same'
    - Flatten
    - Dense(512, relu)
    - Dense(256, relu)
    - Dual output heads:
        * Value head: Dense(1, linear) - state value estimation
        * Policy head: Dense(4, softmax) - action probabilities
    """
    inputs = keras_module.Input(shape=input_shape, name='board')

    x = layers_module.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv1')(inputs)
    x = layers_module.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2')(x)
    x = layers_module.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3')(x)

    x = layers_module.Flatten(name='flatten')(x)

    x = layers_module.Dense(512, activation='relu', name='dense1')(x)
    x = layers_module.Dense(256, activation='relu', name='dense2')(x)

    # The heads are pinned to float32 so that a mixed_float16 global policy
    # cannot push the softmax (and the value regression target) into a dtype
    # where small probabilities collapse to zero.
    value_output = layers_module.Dense(
        1, activation='linear', dtype='float32', name=VALUE_HEAD
    )(x)
    policy_output = layers_module.Dense(
        4, activation='softmax', dtype='float32', name=POLICY_HEAD
    )(x)

    return keras_module.Model(
        inputs=inputs,
        outputs=[value_output, policy_output],
        name=name,
    )


def Game2048CNN(name: str = "game2048_cnn", input_shape=INPUT_SHAPE) -> keras.Model:
    """
    Build the 2048 CNN as a functional Keras model with dual output heads.

    Args:
        name: Name of the model
        input_shape: Shape of a single encoded board (default: (4, 4, 16))

    Returns:
        keras.Model with outputs (value, policy)
    """
    return _build_architecture(keras, layers, name, input_shape)


def build_export_model(source_model: keras.Model = None,
                       name: str = "game2048_cnn",
                       input_shape=INPUT_SHAPE):
    """
    Build a Keras 2 (tf_keras) copy of the network for TensorFlow.js export.

    The tfjs converter does not understand Keras 3 topology: it emits
    `batch_shape` where tfjs-layers expects `batch_input_shape`, serialises
    dtypes as DTypePolicy objects, and uses the Keras 3 `inbound_nodes` format.
    A model converted straight from Keras 3 therefore fails in the browser with
    "An InputLayer should be passed either a `batchInputShape` or an
    `inputShape`".

    Rebuilding the identical architecture under tf_keras and copying the weights
    across sidesteps all of that while leaving the training stack on modern
    Keras. The layer order is identical, so `get_weights()`/`set_weights()`
    line up positionally and the copy is numerically exact.

    Args:
        source_model: Trained Keras 3 model whose weights should be copied
        name: Name of the model
        input_shape: Shape of a single encoded board

    Returns:
        tf_keras.Model with outputs (value, policy)
    """
    import tf_keras

    export_model = _build_architecture(
        tf_keras, tf_keras.layers, name, input_shape
    )

    if source_model is not None:
        source_weights = source_model.get_weights()
        target_weights = export_model.get_weights()

        if len(source_weights) != len(target_weights):
            raise ValueError(
                f"Cannot export: model has {len(source_weights)} weight arrays, "
                f"the export architecture has {len(target_weights)}. The trained "
                f"model does not match the architecture in model.py."
            )

        for index, (source, target) in enumerate(zip(source_weights, target_weights)):
            if source.shape != target.shape:
                raise ValueError(
                    f"Cannot export: weight {index} has shape {source.shape}, "
                    f"the export architecture expects {target.shape}. The trained "
                    f"model does not match the architecture in model.py."
                )

        export_model.set_weights(source_weights)

    return export_model


def create_model(input_shape=INPUT_SHAPE) -> keras.Model:
    """
    Factory function to create the Game2048CNN model.

    Args:
        input_shape: Shape of input tensor (default: (4, 4, 16))

    Returns:
        Game2048CNN model, already built (functional models are built on creation)
    """
    return Game2048CNN(input_shape=input_shape)


def compile_model(model: keras.Model, learning_rate: float = 0.001) -> keras.Model:
    """
    Compile the model with appropriate losses and optimizers.

    Args:
        model: Game2048CNN model instance
        learning_rate: Learning rate for optimizer

    Returns:
        Compiled model
    """
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

    # Losses/metrics are keyed by output name, which only resolves correctly
    # because the model is functional and its heads are named.
    losses = {
        VALUE_HEAD: 'mse',  # Mean Squared Error for value regression
        POLICY_HEAD: 'categorical_crossentropy',  # Cross-entropy for policy
    }

    loss_weights = {
        VALUE_HEAD: 1.0,
        POLICY_HEAD: 1.0,
    }

    metrics = {
        VALUE_HEAD: ['mae'],  # Mean Absolute Error
        POLICY_HEAD: ['accuracy'],  # Classification accuracy
    }

    model.compile(
        optimizer=optimizer,
        loss=losses,
        loss_weights=loss_weights,
        metrics=metrics,
    )

    return model


if __name__ == "__main__":
    # Test the model creation and basic functionality
    print("Testing Game2048CNN Model")
    print("=" * 50)

    # Create model
    model = create_model()

    # Print model summary
    print("Model Architecture:")
    model.summary()

    # Test with dummy input
    batch_size = 2
    dummy_input = tf.random.normal((batch_size,) + INPUT_SHAPE)

    print(f"\nTesting with input shape: {dummy_input.shape}")

    # Forward pass
    value_output, policy_output = model(dummy_input)

    print(f"Value output shape: {value_output.shape}")
    print(f"Policy output shape: {policy_output.shape}")

    # Verify output shapes
    assert value_output.shape == (batch_size, 1), f"Expected value shape ({batch_size}, 1), got {value_output.shape}"
    assert policy_output.shape == (batch_size, 4), f"Expected policy shape ({batch_size}, 4), got {policy_output.shape}"

    # Verify policy outputs sum to 1 (softmax property)
    policy_sums = tf.reduce_sum(policy_output, axis=1)
    print(f"Policy output sums (should be ~1.0): {policy_sums.numpy()}")

    # Test compilation
    compiled_model = compile_model(model)
    print("\n✅ Model compiled successfully!")

    # Test prediction
    print("\nTesting prediction...")
    predictions = compiled_model.predict(dummy_input, verbose=0)
    value_pred, policy_pred = predictions

    print(f"Sample value prediction: {value_pred[0][0]:.4f}")
    print(f"Sample policy prediction: {policy_pred[0]}")

    print("\n🎉 All tests passed! Model is working correctly.")
