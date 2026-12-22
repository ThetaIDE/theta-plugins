# 1.2.1

Declares the papers the package is tied to (`references`). Requires a Theta host with SDK 3.11 or later.

# 1.2.0

Compatibility is declared once, as capability `requires` rules in the manifest. The package-level `paradigms` list, profile `compatible_paradigms`, `execution_features.input_types` and class-level `get_supported_paradigms` are gone; nothing reads them. Requires an IDE with Theta SDK 3.1 (the compatibility-requirements release); earlier IDEs reject the manifest. Acrobot and Pendulum are blocked outside online RL by a rule on `env.env_id`; CartPole and MountainCar remain available to online and offline RL. The CartPole profile drops `symbolic_observation_builder`, which nothing reads: a model selects its symbolic state builder itself (BlendRL's `model.symbolic_state`). The `cartpole_symbolic_observation` export remains.
