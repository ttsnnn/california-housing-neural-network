# California Housing — Neural Network Regression

## Overview

This project uses a neural network built with TensorFlow and Keras to predict median house values in California districts based on eight numerical features from the California Housing dataset.

The notebook covers data preprocessing, model creation with Sequential and Functional APIs, architecture experiments, regularization techniques, learning rate adjustments, and final model evaluation.

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset

The project uses the **California Housing dataset** provided by `tf.keras.datasets.california_housing`.

The dataset contains 20,640 observations derived from the 1990 U.S. Census. Each observation represents a California district and includes eight numerical features:

- Median income
- Median house age
- Average rooms per household
- Average bedrooms per household
- Population
- Average household occupancy
- Latitude
- Longitude

The target variable is the median house value, expressed in US dollars.

The dataset is divided into:
- Training set
- Validation set
- Test set

The input features are standardized using `StandardScaler`. Target values are divided by 100,000 to make the model's output scale easier to handle during training.

## Methodology

### 1. Data Exploration and Preprocessing

- Loaded the California Housing dataset.
- Examined descriptive statistics and missing values.
- Visualized the distribution of house values.
- Split the original training data into training and validation subsets.
- Standardized features using `StandardScaler`, fitted only on the training data.

### 2. Model Architecture

Created the same fully connected neural network using two Keras APIs:

- **Sequential API** — a straightforward stack of layers.
- **Functional API** — a more flexible approach to defining model connections.

Both models use two hidden Dense layers with 64 neurons and ReLU activation, followed by a single output neuron for regression.

The models were trained with the same random seed and parameters to compare their validation loss.

### 3. Architecture and Hyperparameter Experiments

A series of experiments was conducted to examine how different model configurations affect regression performance.

The experiments included:

- Increasing the number of training epochs.
- Increasing the number of neurons and hidden layers.
- Adding Dropout layers.
- Adjusting the batch size.
- Comparing Adam and SGD optimizers.
- Comparing ReLU and ELU activation functions.
- Applying L2 regularization.
- Changing the learning rate.
- Using `ReduceLROnPlateau` to adjust the learning rate when validation loss stops improving.

### 4. Final Model

The selected architecture consists of:

- Input layer with 8 features.
- Dense layer with 128 neurons and ReLU activation.
- Dropout layer with a rate of 0.2.
- Dense layer with 128 neurons and ReLU activation.
- Dropout layer with a rate of 0.2.
- Output layer with 1 neuron.

Training configuration:
- Optimizer: Adam
- Initial learning rate: 0.001
- Loss function: Mean Squared Error (MSE)
- Metric: Mean Absolute Error (MAE)
- Batch size: 32
- Maximum number of epochs: 100
- Learning rate scheduler: `ReduceLROnPlateau`

A `ModelCheckpoint` callback saves the weights from the epoch with the lowest validation loss.

## Results and Observations

| Experiment | Configuration | Best validation MSE |
|---|---|---:|
| Baseline | 2 × 64, ReLU, Adam | 0.2891 |
| Increased epochs | Baseline, 100 epochs | 0.2818 |
| Wider network | 2 × 128, ReLU | 0.2734 |
| Deeper network | 3 × 64, ReLU | 0.2856 |
| Dropout | 2 × 128, Dropout 0.2 | 0.2647 |
| Dropout + more epochs | 2 × 128, Dropout 0.2, 100 epochs | 0.2529 |
| Adaptive learning rate | Dropout + ReduceLROnPlateau | 0.2544 |

Main observations:

- Sequential and Functional API models produced identical validation loss curves when using the same architecture, parameters, and random seed.
- Increasing the number of neurons from 64 to 128 improved validation performance more than adding another hidden layer.
- Dropout helped reduce the gap between training and validation loss.
- Training for more epochs improved the Dropout model's validation result.
- `ReduceLROnPlateau` produced a result close to the best Dropout experiment, with smoother validation loss changes.
- SGD, ELU activation, L2 regularization, and a higher learning rate did not provide a meaningful improvement in the tested configurations.

The final model uses the Dropout architecture with adaptive learning rate adjustment.

## Model Saving and Evaluation

The final training process includes:

- Saving the best weights with `ModelCheckpoint`.
- Loading the saved weights into a new model instance.
- Evaluating the model on the held-out test set.
- Saving the complete model in the `.keras` format.
- Loading the saved model and checking that its predictions match those of the original model.

The final test MAE is calculated in the original currency scale by multiplying the scaled MAE by 100,000.

## Running the Project

Clone the repository:

```bash
git clone https://github.com/ttsnnn/california-housing-neural-network.git
cd california-housing-neural-network
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Open and run the notebook:

```text
notebooks/california_housing_regression.ipynb
```

The dataset is loaded automatically through TensorFlow Keras.

## Academic Context

University laboratory assignment focused on regression with neural networks, TensorFlow/Keras model construction, training optimization, regularization, and model evaluation.
