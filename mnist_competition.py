#!/usr/bin/env python3

import argparse
import lzma
import os
import pickle
import sys
from typing import Optional
import urllib.request

import numpy as np
import numpy.typing as npt

from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, root_mean_squared_error, r2_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


parser = argparse.ArgumentParser()
parser.add_argument("--predict", default=None, type=str, help="Path to the dataset to predict")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--seed", default=42, type=int, help="Random seed")
parser.add_argument("--model_path", default="model1_compressed.model", type=str, help="Model path") # Multimodels 


class Dataset:
    """MNIST Dataset."""

    def __init__(self, name="mnist.train.npz", data_size=None, url="https://ufal.mff.cuni.cz/~courses/npfl129/2425/datasets/"):
        if not os.path.exists(name):
            print("Downloading dataset {}...".format(name), file=sys.stderr)
            urllib.request.urlretrieve(url + name, filename="{}.tmp".format(name))
            os.rename("{}.tmp".format(name), name)

        dataset = np.load(name)
        for key, value in dataset.items():
            setattr(self, key, value[:data_size])
        self.data = self.data.reshape([-1, 28*28]).astype(float)


def compress_mlp_model(mlp_model):
    mlp_model._optimizer = None  

    for i in range(len(mlp_model.coefs_)):
        mlp_model.coefs_[i] = mlp_model.coefs_[i].astype(np.float16)
    
    for i in range(len(mlp_model.intercepts_)):
        mlp_model.intercepts_[i] = mlp_model.intercepts_[i].astype(np.float16)


def main(args: argparse.Namespace) -> Optional[np.ndarray]:
    if args.predict is None:
        np.random.seed(args.seed)
        train = Dataset()

        regressor1 = MLPClassifier(hidden_layer_sizes=(500,))
        regressor2 = MLPClassifier(hidden_layer_sizes=(1000,))
        regressor3 = MLPClassifier(hidden_layer_sizes=(1500,))
        regressor4 = MLPClassifier(hidden_layer_sizes=(1000, 1000))
        regressor5 = MLPClassifier(hidden_layer_sizes=(2500,))

        
        model1 = Pipeline([
            ('scaler', StandardScaler()),
            ('classify', regressor1)
        ])
        model2 = Pipeline([
            ('scaler', StandardScaler()),
            ('classify', regressor2)
        ])
        model3 = Pipeline([
            ('scaler', StandardScaler()),
            ('classify', regressor3)
        ])
        model4 = Pipeline([
            ('scaler', StandardScaler()),
            ('classify', regressor4)
        ])
        model5 = Pipeline([
            ('scaler', StandardScaler()),
            ('classify', regressor5)
        ])


        model1.fit(train.data, train.target)
        model2.fit(train.data, train.target)
        model3.fit(train.data, train.target)
        model4.fit(train.data, train.target)
        model5.fit(train.data, train.target)

        compress_mlp_model(model1.named_steps['classify'])
        compress_mlp_model(model2.named_steps['classify'])
        compress_mlp_model(model3.named_steps['classify'])
        compress_mlp_model(model4.named_steps['classify'])
        compress_mlp_model(model5.named_steps['classify'])

        with lzma.open(args.model_path, "wb") as model_file1:
            pickle.dump(model1, model_file1)

        with lzma.open("model2_compressed.model", "wb") as model_file2:
            pickle.dump(model2, model_file2)

        with lzma.open("model3_compressed.model", "wb") as model_file3:
            pickle.dump(model3, model_file3)

        with lzma.open("model4_compressed.model", "wb") as model_file4:
            pickle.dump(model4, model_file4)

        with lzma.open("model5_compressed.model", "wb") as model_file5:
            pickle.dump(model5, model_file5)

    else:
        def load_and_decompress_model(model_path):
            """Load the compressed model and convert its weights back to float32."""
            with lzma.open(model_path, "rb") as model_file:
                model = pickle.load(model_file)

            for i in range(len(model.named_steps['classify'].coefs_)):
                model.named_steps['classify'].coefs_[i] = model.named_steps['classify'].coefs_[i].astype(np.float32)

            for i in range(len(model.named_steps['classify'].intercepts_)):
                model.named_steps['classify'].intercepts_[i] = model.named_steps['classify'].intercepts_[i].astype(np.float32)

            return model

        def get_majority_vote_prediction(models, data):
            predictions = np.array([model.predict(data) for model in models])
            majority_vote_predictions = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=predictions)
            return majority_vote_predictions
        
        def get_prediction(isSingleModel, data):
            if (isSingleModel):
                with lzma.open(args.model_path, "rb") as model_file:
                    model = pickle.load(model_file)
                return model.predict(data)

            model_paths = [args.model_path, "model2_compressed.model", "model3_compressed.model", "model4_compressed.model", "model5_compressed.model", "model6_compressed.model"]
            models = [load_and_decompress_model(path) for path in model_paths]

            return get_majority_vote_prediction(models, data)  
                
    
        test = Dataset(args.predict)
       
        predictions = get_prediction(False, test.data) # multiple models
        
        # accuracy = accuracy_score(test.target, predictions) * 100 
        # print("Accuracy:", accuracy)
        # print(F"root mean squared{root_mean_squared_error(predictions, test.target)}")
        # r2 = r2_score(test.target, predictions)
        # print(f"R-squared (R²) score: {r2}")

        return predictions


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
