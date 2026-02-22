#!/usr/bin/env python3

import argparse
import lzma
import os
import pickle
import sys
from typing import Optional
import urllib.request

import numpy as np

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--predict", default=None, type=str, help="Path to the dataset to predict")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--seed", default=42, type=int, help="Random seed")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--model_path", default="diacritization.model", type=str, help="Model path")


class Dataset:
    LETTERS_NODIA = "acdeeinorstuuyz"
    LETTERS_DIA = "áčďéěíňóřšťúůýž"

    # A translation table usable with `str.translate` to rewrite characters with dia to the ones without them.
    DIA_TO_NODIA = str.maketrans(LETTERS_DIA + LETTERS_DIA.upper(), LETTERS_NODIA + LETTERS_NODIA.upper())

    def __init__(self,
                 name="fiction-train.txt",
                 url="https://ufal.mff.cuni.cz/~courses/npfl129/2425/datasets/"):
        if not os.path.exists(name):
            print("Downloading dataset {}...".format(name), file=sys.stderr)
            licence_name = name.replace(".txt", ".LICENSE")
            urllib.request.urlretrieve(url + licence_name, filename=licence_name)
            urllib.request.urlretrieve(url + name, filename="{}.tmp".format(name))
            os.rename("{}.tmp".format(name), name)

        # Load the dataset and split it into `data` and `target`.
        with open(name, "r", encoding="utf-8-sig") as dataset_file:
            self.target = dataset_file.read()
        self.data = self.target.translate(self.DIA_TO_NODIA)


class CharClass:
    apex_map = {
        'a': 'á', 'e': 'é', 'i': 'í', 'o': 'ó', 'u': 'ú', 'y': 'ý',
        'A': 'Á', 'E': 'É','I': 'Í', 'O': 'Ó', 'U': 'Ú', 'Y': 'Ý'
    }
    caron_overring_map = {
        'c': 'č', 'd': 'ď', 'e': 'ě', 'n': 'ň', 'r': 'ř', 's': 'š', 't': 'ť', 'z': 'ž',
        'C': 'Č', 'D': 'Ď', 'E': 'Ě', 'N': 'Ň', 'R': 'Ř', 'S': 'Š', 'T': 'Ť', 'Z': 'Ž',
        'u': 'ů', 'U': 'Ů'
    }
    class_maps = (apex_map, caron_overring_map)
    # apex
    apex = set(apex_map.values())
    # caron
    caron_overring = set(caron_overring_map.values())
    # overring
    # all chars
    chars = [*'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ&!(),-.:;?\'"\n 0123456789áéíóúýÁÉÍÓÚÝčďěňřšťžČĎĚŇŘŠŤŽůŮ']
    # default class complement
    default = set(chars).difference(apex.union(caron_overring))
    without_accent = default.difference(set(apex_map.keys()).union(set(caron_overring_map.keys())))

    @classmethod
    def encode(cls, char):
        return [
            char in cls.default,
            char in cls.apex,
            char in cls.caron_overring
        ]

    @classmethod
    def has_mapping(cls, char, class_index):
        return char in cls.class_maps[class_index - 1]

    @classmethod
    def map_char(cls, char, class_index):
        return cls.class_maps[class_index - 1][char]


def encode_data_target(data: str, target: str) -> ([[str]], [[bool]]):
    window_size = 4
    encoded_data = []
    encoded_target = []

    data = (' ' * window_size) + data + (' ' * window_size)
    for i in range(window_size, len(data) - window_size):
        if data[i] not in CharClass.without_accent:
            encoded_data.append([*data[i - window_size: i + window_size + 1]])
            encoded_target.append(CharClass.encode(target[i - window_size]))

    ohe = OneHotEncoder(categories=[CharClass.chars for i in range(2 * window_size + 1)])
    encoded_data = ohe.fit_transform(encoded_data)
    return encoded_data, encoded_target

def compress_mlp(mlp):
    mlp._optimizer = None  
    for i in range(len(mlp.coefs_)):
        mlp.coefs_[i] = mlp.coefs_[i].astype(np.float16)
    for i in range(len(mlp.intercepts_)):
        mlp.intercepts_[i] = mlp.intercepts_[i].astype(np.float16)

def main(args: argparse.Namespace) -> Optional[str]:
    if args.predict is None:
        # We are training a model.
        np.random.seed(args.seed)
        train = Dataset()

        train_data, train_target = encode_data_target(train.data, train.target)

        # TODO: Train a model on the given dataset and store it in `model`.
        model = MLPClassifier(hidden_layer_sizes=(500,), verbose=True, max_iter=40)

        model.fit(train_data, train_target)

        #compress_mlp(model)

        # Serialize the model.
        with lzma.open(args.model_path, "wb") as model_file:
            pickle.dump(model, model_file)

    else:
        # Use the model and return test set predictions.
        test = Dataset(args.predict)

        with lzma.open(args.model_path, "rb") as model_file:
            model = pickle.load(model_file)

        # TODO: Generate `predictions` with the test set predictions. Specifically,
        # produce a diacritized `str` with exactly the same number of words as `test.data`.

        test_data, test_target = encode_data_target(test.data, test.target)

        predictions = model.predict_proba(test_data)

        data_len = test_data.shape[0]
        
        text_parts = []
        skip = 0
        i = 0
        while i < data_len:
            while True:
                if test.data[i + skip] in CharClass.without_accent:
                    text_parts.append(test.data[i + skip])
                    skip += 1
                    break
                char_class = np.argmax(predictions[i])
                c = test.data[i + skip]
                if char_class == 0:
                    text_parts.append(c)
                    i += 1
                    break
                if CharClass.has_mapping(c, char_class):
                    text_parts.append(CharClass.map_char(c, char_class))
                    i += 1
                    break
                predictions[i][char_class] = 0

        predicted_text = ''.join(text_parts) + test.data[i + skip:]

        return predicted_text


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
