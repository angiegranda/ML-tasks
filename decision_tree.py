#!/usr/bin/env python3

import argparse

import heapq

import numpy as np
import sklearn.datasets
from sklearn.metrics import accuracy_score
import sklearn.model_selection


parser = argparse.ArgumentParser()

# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--criterion", default="gini", type=str, help="Criterion to use; either `gini` or `entropy`")
parser.add_argument("--dataset", default="wine", type=str, help="Dataset to use")
parser.add_argument("--max_depth", default=None, type=int, help="Maximum decision tree depth")
parser.add_argument("--max_leaves", default=None, type=int, help="Maximum number of leaf nodes")
parser.add_argument("--min_to_split", default=2, type=int, help="Minimum examples required to split")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--seed", default=42, type=int, help="Random seed")
parser.add_argument("--test_size", default=0.25, type=lambda x: int(x) if x.isdigit() else float(x), help="Test size")
# If you add more arguments, ReCodEx will keep them with your default values.


class DecisionTreeClassifier:

    class Node:

        def __init__(self, instances, prediction):
            self.is_leave = True
            self.instances = instances
            self.prediction = prediction

        def update(self, feature, split_value, left, right):
            self.is_leave = False
            self.feature = feature
            self.split_value = split_value
            self.left = left
            self.right = right

    class SplitHeap:
        
        def __init__(self, tree):
            self.tree = tree
            self.heap = []
            self.push(self.tree._DecisionTreeClassifier__root, 0, 0)

        def empty(self):
            return len(self.heap) == 0

        def push(self, node, depth, index):
            best_split = self.tree._DecisionTreeClassifier__get_best_split(node)
            heapq.heappush(self.heap, (
                best_split[0],
                index,
                depth,
                *best_split[1: ],
                node
            ))

        def splitpop(self):
            _, _, depth, feature, split_value, left_instances, right_instances, node = heapq.heappop(self.heap)
            node.update(feature,
                        split_value,
                        self.tree._DecisionTreeClassifier__create_leave(left_instances),
                        self.tree._DecisionTreeClassifier__create_leave(right_instances))
            return (node, depth)

    def __init__(self, **kwargs):
        self.__max_depth = kwargs['max_depth'] if 'max_depth' in kwargs else None
        self.__min_split = kwargs['min_split'] if 'min_split' in kwargs else None
        self.__max_leaves = kwargs['max_leaves'] if 'max_leaves' in kwargs else None
        criterion = kwargs['criterion'] if 'criterion' in kwargs else 'entropy'
        if criterion not in ('entropy', 'gini'):
            raise f'{criterion} not supported'
        self.__criterion = getattr(self, f'_{self.__class__.__name__}__criterion_{criterion}')

    def __criterion_gini(self, instances):
        value_counts = np.bincount(self.__target[instances])
        return np.sum(value_counts * (1 - value_counts / instances.shape[0]))

    def __criterion_entropy(self, instances):
        value_counts = np.bincount(self.__target[instances])
        value_counts = value_counts[np.nonzero(value_counts)]
        return -np.sum(value_counts * np.log(value_counts / instances.shape[0]))

    def __get_best_split(self, node):
        best_criterion = None
        for feature in range(self.__data.shape[1]):
            feature_values = self.__data[node.instances, feature]
            unique_feature_values = np.unique(feature_values)
            split_values = (sum(pair) / 2 for pair in zip(unique_feature_values, unique_feature_values[1: ]))
            for split_value in split_values:
                left_instances = node.instances[feature_values <= split_value]
                right_instances = node.instances[feature_values > split_value]
                criterion = self.__criterion(left_instances) + self.__criterion(right_instances)
                if best_criterion is None or criterion < best_criterion:
                    best_criterion = criterion
                    best_feature = feature
                    best_split_value = split_value
                    best_left_instances = left_instances
                    best_right_instances = right_instances
        return (
            best_criterion - self.__criterion(node.instances),
            best_feature,
            best_split_value,
            best_left_instances,
            best_right_instances
        )

    def __satisfies_constraints(self, node, depth):
        return (
            (self.__max_depth is None or depth < self.__max_depth)
            and node.instances.shape[0] >= self.__min_split
            and np.any(self.__target[node.instances] != node.prediction)
        )

    def __create_leave(self, instances):
        return DecisionTreeClassifier.Node(instances, np.argmax(np.bincount(self.__target[instances])))

    def __split_recursive(self, node, depth):
        if not self.__satisfies_constraints(node, depth):
            return

        _, feature, split_value, left_instances, right_instances = self.__get_best_split(node)
        node.update(feature, split_value, self.__create_leave(left_instances), self.__create_leave(right_instances))
        self.__split_recursive(node.left, depth + 1)
        self.__split_recursive(node.right, depth + 1)

    def __split_adaptive(self):
        heap = DecisionTreeClassifier.SplitHeap(self)
        for i in range(self.__max_leaves - 1):
            if heap.empty():
                break
            node, depth = heap.splitpop()
            if self.__satisfies_constraints(node.left, depth + 1):
                heap.push(node.left, depth + 1, 2 * i + 1)
            if self.__satisfies_constraints(node.right, depth + 1):
                heap.push(node.right, depth + 1, 2 * i + 2)

    def fit(self, data, target):
        self.__data = data
        self.__target = target
        self.__root = self.__create_leave(np.arange(data.shape[0]))

        if self.__max_leaves is None:
            self.__split_recursive(self.__root, 0)
        else:
            self.__split_adaptive()

    def predict(self, data):
        prediction = np.zeros(data.shape[0])
        for row in range(data.shape[0]):
            node = self.__root
            while not node.is_leave:
                node = node.left if data[row][node.feature] <= node.split_value else node.right
            prediction[row] = node.prediction
        return prediction


def main(args: argparse.Namespace) -> tuple[float, float]:
    # Use the given dataset.
    data, target = getattr(sklearn.datasets, "load_{}".format(args.dataset))(return_X_y=True)

    # Split the data randomly to train and test using `sklearn.model_selection.train_test_split`,
    # with `test_size=args.test_size` and `random_state=args.seed`.
    train_data, test_data, train_target, test_target = sklearn.model_selection.train_test_split(
        data, target, test_size=args.test_size, random_state=args.seed)

    # TODO: Manually create a decision tree on the training data.
    #
    # - For each node, predict the most frequent class (and the one with
    #   the smallest number if there are several such classes).
    #
    # - When splitting a node, consider the features in sequential order, then
    #   for each feature consider all possible split points ordered in ascending
    #   value, and perform the first encountered split decreasing the criterion
    #   the most. Each split point is an average of two nearest unique feature values
    #   of the instances corresponding to the given node (e.g., for four instances
    #   with values 1, 7, 3, 3, the split points are 2 and 5).
    #
    # - Allow splitting a node only if:
    #   - when `args.max_depth` is not `None`, its depth must be less than `args.max_depth`
    #     (depth of the root node is zero);
    #   - when `args.max_leaves` is not `None`, there are less than `args.max_leaves` leaves
    #     (a leaf is a tree node without children);
    #   - there are at least `args.min_to_split` corresponding instances;
    #   - the criterion value is not zero.
    #
    # - When `args.max_leaves` is `None`, use recursive (left descendants first, then
    #   right descendants) approach, splitting every node if the constraints are valid.
    #   Otherwise (when `args.max_leaves` is not `None`), repeatably split a leaf where the
    #   constraints are valid and the overall criterion value ($c_left + c_right - c_node$)
    #   decreases the most. If there are several such nodes, choose the one
    #   which was created sooner (a left child is considered to be created
    #   before a right child).

    dtc = DecisionTreeClassifier(max_depth=args.max_depth,
                                 min_split=args.min_to_split,
                                 max_leaves=args.max_leaves,
                                 criterion=args.criterion)

    dtc.fit(train_data, train_target)

    # TODO: Finally, measure the training and testing accuracy.
    train_accuracy = accuracy_score(train_target, dtc.predict(train_data))
    test_accuracy = accuracy_score(test_target, dtc.predict(test_data))

    return 100 * train_accuracy, 100 * test_accuracy


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    train_accuracy, test_accuracy = main(main_args)

    print("Train accuracy: {:.1f}%".format(train_accuracy))
    print("Test accuracy: {:.1f}%".format(test_accuracy))
