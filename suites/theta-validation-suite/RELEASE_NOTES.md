# 1.4.0

Experiments no longer name `theta_validation/_base` in their defaults: a folder's `_base.yaml` applies to every experiment below it on its own, and naming it is an error. Requires an IDE with Theta SDK 3.8, the first whose composer applies group defaults implicitly; earlier IDEs would compose these experiments without their group defaults.

The group defaults no longer select a top-level agent (`override /agent`), which the config language rejects; each experiment names its algorithm under `methods.<name>.agent`. With 1.3.0 every case, the smoke run included, failed on that setting instead of its own.

# 1.3.0

Compatibility is declared once, as capability `requires` rules in the manifest. The package-level `paradigms` list, profile `compatible_paradigms`, `execution_features.input_types` and class-level `get_supported_paradigms` are gone; nothing reads them. Requires an IDE with Theta SDK 3.1 (the compatibility-requirements release); earlier IDEs reject the manifest. Checks no profile `compatible_paradigms`; incompatible-algorithm cases expect the algorithm's own paradigm rule.
