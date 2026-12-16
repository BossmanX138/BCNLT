# BossCrafts Pantheon

**BossCrafts Pantheon** is the name of the first native 540M BossCrafts model.
For short, call it **Pantheon**.
Its production configuration has 540,094,726 parameters, 24 layers, a width of
1,280, 20 attention heads, and a 2,048-token context. It uses the frozen native
BCNLT 65,536-token vocabulary.

The name does not change the model fingerprint, tokenizer binding, or checkpoint
lineage. A trained Pantheon checkpoint must still be identified by its actual
training and evaluation receipts. The architecture currently passes a no-update
GPU resource preflight; calibration and training promotion remain outstanding.
