# Use the normal isolated hardware probe unless the worker made an explicit
# choice. A headless worker can have MLX installed with zero Metal devices.

# The suite exercises dispatch mechanics on small matrices. Switch off the
# default "keep small / transfer-bound work on the CPU when uncalibrated" rule
# so those tests still reach the backend under test; the rule itself is
# covered by its own tests.
options(amatrix.uncalibrated_min_elements = 0)
