from dataclasses import asdict
from model import InferenceConfig

# Test 1: Default configuration
default_config = InferenceConfig()

print("Default configuration:")
print(asdict(default_config))


# Test 2: Custom configuration
custom_config = InferenceConfig(
    temperature=0.7,
    top_p=0.8,
    top_k=40
)

print("\nCustom configuration:")
print(asdict(custom_config))


# Test 3: Invalid configuration
print("\nValidation test:")

try:
    InferenceConfig(temperature=-1)

    raise AssertionError(
        "Invalid configuration was accepted"
    )

except ValueError as error:
    print("Validation passed:", error)
