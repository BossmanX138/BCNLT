import copy

import torch

from bosscrafts_model.offloaded_adamw import OffloadedAdamW


def test_offloaded_adamw_matches_reference_with_accumulation_and_restore():
    torch.manual_seed(7)
    reference = torch.nn.Linear(5, 3)
    model = copy.deepcopy(reference)
    ordinary = torch.optim.AdamW(reference.parameters(), lr=0.001, foreach=False)
    offloaded = OffloadedAdamW(model.parameters(), lr=0.001)
    for step in range(3):
        ordinary.zero_grad()
        offloaded.zero_grad()
        for _ in range(2):
            inputs = torch.randn(4, 5)
            reference(inputs).square().mean().backward()
            model(inputs).square().mean().backward()
        assert all(parameter.grad is None for parameter in model.parameters())
        assert offloaded.gradients_finite()
        ordinary.step()
        offloaded.step()
        for expected, actual in zip(reference.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        if step == 1:
            state = copy.deepcopy(offloaded.state_dict())
            replacement = copy.deepcopy(model)
            offloaded = OffloadedAdamW(replacement.parameters(), lr=0.001)
            offloaded.load_state_dict(state)
            model = replacement
