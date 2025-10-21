# Introduction to TensorFlow: MNIST & Linear Regression

This repository contains a Python script demonstrating two fundamental examples using TensorFlow:

1.  **MNIST Digit Classification:** Setting up a complete data pipeline using `tensorflow_datasets` for image classification.
2.  **Simple Linear Regression:** Building a model from scratch to fit synthetic data generated with `numpy`.

The script is structured to be run in cells (e.g., in a Jupyter Notebook or IDE like VS Code or Spyder), but it can also be run as a whole.

## Part 1: MNIST Digit Classification

This section of the script focuses on the data preparation required for a common image classification task. It does not define a new model but rather prepares the data and then calls `.compile()`, `.fit()`, and `.evaluate()` on a (presumed) existing `model` variable.

### Key Concepts Demonstrated:

  * **Loading Data:** Uses `tensorflow_datasets` (tfds) to load the MNIST dataset, complete with metadata.
  * **Train/Validation Split:** Programmatically splits the original 'train' set into separate training (90%) and validation (10%) sets.
  * **Preprocessing:**
      * **Scaling:** Defines a `scale` function to normalize image pixels from the [0, 255] range to [0, 1].
      * **Mapping:** Applies the `scale` function to the datasets using `.map()`.
  * **Input Pipeline:**
      * **Shuffling:** Uses `.shuffle()` with a `BUFFER_SIZE` to randomize the training data.
      * **Batching:** Uses `.batch()` to group the data into batches for training, validation, and testing.
  * **Training & Evaluation:** Shows the standard calls to `model.fit()` and `model.evaluate()` using the prepared `tf.data.Dataset` objects.

## Part 2: Simple Linear Regression

This section is a self-contained example of building and training a simple linear model to discover the parameters of a known function.

### Key Concepts Demonstrated:

  * **Synthetic Data:** Uses `numpy` to generate 1,000 data points based on the function $f(x, z) = 2x - 3z + 5 + \text{noise}$.
  * **Data Handling:** Saves and loads the generated data using `np.savez` and `np.load`.
  * **Model Definition:** Builds a minimal `tf.keras.Sequential` model with a single `Dense` layer to learn the underlying weights (target: `[2, -3]`) and bias (target: `5`).
  * **Custom Optimizer:** Uses a custom `tf.keras.optimizers.SGD` (Stochastic Gradient Descent) optimizer with a specified learning rate.
  * **Training:** Fits the model to the synthetic data using `mean_squared_error` as the loss function.
  * **Analysis:** After training, it extracts the final weights and bias from the model to check if they converged close to the original parameters.
  * **Prediction & Visualization:** Uses `model.predict_on_batch()` to get the model's outputs and `matplotlib` to plot the predictions against the actual target values.

## Requirements

To run this script, you will need the following Python libraries:

  * `tensorflow`
  * `tensorflow_datasets`
  * `numpy`
  * `matplotlib`

You can install them using `pip`:

```bash
pip install tensorflow tensorflow-datasets numpy matplotlib
```

## How to Run

1.  **Clone the Repository:**

    ```bash
    git clone <your-repo-url>
    cd <your-repo-directory>
    ```

2.  **Install Dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

    *(Note: You may need to create a `requirements.txt` file with the libraries listed above.)*

3.  **Run the Script:**

    ```bash
    python your_script_name.py
    ```

When you run the script:

  * The MNIST dataset will be downloaded by `tensorflow_datasets` (if not already cached).
  * The linear regression data will be generated and saved as `TF_intro.npz` in the same directory.
  * Training output will be printed to the console.
  * A plot showing the regression results (predictions vs. targets) will be displayed.
