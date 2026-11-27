import numpy as np


class AgentMix:
    weight_shape = (2, 4)

    def __init__(self, x, y, mutation_rate, altruism_level=0, weights=None):
        if altruism_level not in (0, 1):
            raise ValueError("altruism_level must be 0 or 1.")
        self.x = x
        self.y = y
        self.energy = 0.0
        self.age = 0
        self.altruism_level = int(altruism_level)
        self.mutation_rate = mutation_rate
        if weights is None:
            self.weights = np.random.randint(0, 2, self.weight_shape)
        else:
            self.weights = self.mutate(weights)

    def mutate(self, weights):
        mutation_mask = np.random.rand(*self.weight_shape) < self.mutation_rate
        new_weights = np.where(mutation_mask, 1 - weights, weights)
        return new_weights.astype(int)

    @staticmethod
    def action_from_weights(weights, *observations):
        return np.dot(weights, observations) % 2