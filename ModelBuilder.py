from abc import ABC, abstractmethod
import tensorflow as tf
import tensorflow_ranking as tfr

class ModelStrategy(ABC):
    @abstractmethod
    def build(self, input_shape, output_units):
        pass
    
    @abstractmethod
    def compile(self, model):
        pass
    
    @abstractmethod
    def train(self, model, data, epochs, batch_size):
        pass

class BaseModelStrategy(ModelStrategy):
    def _create_callbacks(self):

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=40,
            restore_best_weights=True,
            min_delta=0.0001
        )
        
        # Reduce LR on plateau
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=20,
            min_lr=1e-6,
            verbose=1
        )

        return [early_stopping, reduce_lr]

    def train(self, model, data, epochs, batch_size):
        X_train, y_train = data
        callbacks = self._create_callbacks()
        
        history = model.fit(
            X_train, 
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            shuffle=True,
            verbose=1
        )
        return history

class LSTMStrategy(BaseModelStrategy):
    def build(self, input_shape, output_units):
        model = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=input_shape),
            tf.keras.layers.LSTM(50, return_sequences=True),
            tf.keras.layers.LSTM(50),
            tf.keras.layers.Dense(output_units)
        ])
        return model

    def compile(self, model):
        optimizer = tf.keras.optimizers.legacy.Adam(
            learning_rate=0.001,
            clipnorm=0.5
        )
        model.compile(optimizer=optimizer, loss=tfr.keras.losses.ListMLELoss())

class RNNStrategy(BaseModelStrategy):
    def build(self, input_shape, output_units):
        model = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=input_shape),
            tf.keras.layers.SimpleRNN(50, return_sequences=True),
            tf.keras.layers.SimpleRNN(50),
            tf.keras.layers.Dense(output_units)
        ])
        return model

    def compile(self, model):
        optimizer = tf.keras.optimizers.legacy.Adam(
            learning_rate=0.001,
            clipnorm=0.5
        )
        model.compile(optimizer=optimizer, loss=tfr.keras.losses.ListMLELoss())

class ComplexCNNLSTMStrategy(BaseModelStrategy):
    def __init__(self, use_onehot=False):
        """
        Parameters:
        -----------
        use_onehot : bool
            If True, model outputs (20,20) shape for one-hot encoding
            If False, model outputs (20,) shape for direct position prediction
        """
        self.use_onehot = use_onehot

    def build(self, input_shape, output_units):
        model = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=input_shape),
            
            # Temporal convolution layers
            tf.keras.layers.Conv2D(64, kernel_size=(3,3), padding='same', activation='gelu'),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dropout(0.1),
            
            tf.keras.layers.Conv2D(64, kernel_size=(3,3), padding='same', activation='gelu'),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dropout(0.1),
            
            # 3D -> 2D transformation
            tf.keras.layers.Reshape((40, 20*64)),
            
            # Bidirectional LSTM layers
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32, return_sequences=True,
                                       dropout=0.1, recurrent_dropout=0.1)),
            tf.keras.layers.LayerNormalization(),
            
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32, dropout=0.1, recurrent_dropout=0.1)),
            tf.keras.layers.LayerNormalization(),
            
            # Dense layers for feature extraction
            tf.keras.layers.Dense(128, activation='gelu',
                    kernel_regularizer=tf.keras.regularizers.l2(0.00001)),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dropout(0.1),
            
            tf.keras.layers.Dense(256, activation='gelu',
                    kernel_regularizer=tf.keras.regularizers.l2(0.00001)),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dropout(0.1),
        ])

        # Add final layers based on output type
        if self.use_onehot:
            # For one-hot encoded output (20,20)
            model.add(tf.keras.layers.Dense(400, activation='gelu'))  # 20 * 20 = 400
            model.add(tf.keras.layers.Reshape((20, 20)))
            model.add(tf.keras.layers.Lambda(lambda x: tf.keras.activations.softmax(x, axis=-1)))
        else:
            # For direct position prediction (20,)
            model.add(tf.keras.layers.Dense(64, activation='gelu',
                    kernel_regularizer=tf.keras.regularizers.l2(0.00001)))
            model.add(tf.keras.layers.LayerNormalization())
            model.add(tf.keras.layers.Dropout(0.1))
            model.add(tf.keras.layers.Dense(output_units))

        return model

    def compile(self, model):
        optimizer = tf.keras.optimizers.legacy.Adam(
            learning_rate=0.001,
            clipnorm=0.5,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07
        )

        if self.use_onehot:
            # For one-hot encoded output
            model.compile(
                optimizer=optimizer,
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
        else:
            # For direct position prediction
            model.compile(
                optimizer=optimizer,
                loss=tf.keras.losses.MeanSquaredError(),
                metrics=['mae']
            )


class ModelBuilder:
    def __init__(self, train_set, test_set, strategy: ModelStrategy):
        self.train_set = train_set
        self.test_set = test_set
        self.strategy = strategy
        self.model = None
        self.history = None

    def build(self, input_shape, output_units):
        self.model = self.strategy.build(input_shape, output_units)
        return self.model

    def compile(self):
        if self.model is None:
            raise ValueError("Model is not built yet.")
        self.strategy.compile(self.model)

    def train(self, epochs, batch_size):
        if self.model is None:
            raise ValueError("Model is not built yet.")
        self.history = self.strategy.train(self.model, self.train_set, epochs, batch_size)
        return self.history

    def predict(self, data):
        if self.model is None:
            raise ValueError("Model is not built yet.")
        # Ensure the input data has the correct shape
        if len(data.shape) == 3:
            data = np.expand_dims(data, axis=0)
        return self.model.predict(data)

# Usage example:
"""
# For Complex CNN-LSTM model
input_shape = (40, 20, 16)  # Adjust based on your data
output_units = 20  # Adjust based on your needs

strategy = ComplexCNNLSTMStrategy()
model_builder = ModelBuilder(
    train_set=(X_train, y_train),
    test_set=(X_test, y_test),
    strategy=strategy
)

model = model_builder.build(input_shape, output_units)
model_builder.compile()
history = model_builder.train(epochs=500, batch_size=32)

# For prediction
predictions = model_builder.predict(test_data)
"""