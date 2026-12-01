"""Numerical regressions for the LTI diagonal and ACT aggregation contract."""

import pytest
import torch
from torch import nn

from open_mythos.main import LTIInjection, MythosConfig, OpenMythos, RecurrentBlock


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_lti_diagonal_is_strictly_inside_unit_interval_at_extremes(dtype):
    injection = LTIInjection(7).to(dtype=dtype)
    with torch.no_grad():
        injection.log_A.copy_(
            torch.tensor([-1000, -20, -1, 0, 1, 20, 1000], dtype=dtype)
        )
    diagonal = injection.get_A()
    assert diagonal.dtype == dtype
    assert bool(torch.isfinite(diagonal).all())
    assert bool(((diagonal > 0) & (diagonal < 1)).all())


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_lti_nominal_and_saturated_gradients_are_finite(dtype):
    injection = LTIInjection(3).to(dtype=dtype)
    with torch.no_grad():
        injection.log_A.copy_(torch.tensor([-1000, 0, 1000], dtype=dtype))
    diagonal = injection.get_A()
    diagonal.sum().backward()
    assert bool(torch.isfinite(injection.log_A.grad).all())
    assert bool(torch.isfinite(injection.log_dt.grad).all())
    assert injection.log_A.grad[1] < 0
    torch.testing.assert_close(
        diagonal[1].float(), torch.tensor(1.0).neg().exp(), rtol=.01, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lti_nominal_discretization_matches_zoh(dtype):
    injection = LTIInjection(5).to(dtype=dtype)
    with torch.no_grad():
        injection.log_A.copy_(torch.linspace(-2, 2, 5, dtype=dtype))
        injection.log_dt.fill_(.25)
    expected = torch.exp(-torch.exp(injection.log_dt + injection.log_A))
    torch.testing.assert_close(injection.get_A(), expected)


class ZeroBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, freqs, mask, cache, cache_key):
        self.calls += 1
        if cache is not None:
            cache[cache_key] = self.calls
        return torch.zeros_like(x)


class ZeroLoRA(nn.Module):
    def forward(self, x, step):
        return torch.zeros_like(x)


class KnownStates(nn.Module):
    def __init__(self, constant=False):
        super().__init__()
        self.calls = 0
        self.constant = constant

    def forward(self, h, e, trans_out):
        self.calls += 1
        return e + (1 if self.constant else self.calls)


class FixedProbabilities(nn.Module):
    def __init__(self, probabilities):
        super().__init__()
        self.register_buffer("probabilities", torch.tensor(probabilities))

    def forward(self, h):
        return self.probabilities.expand(h.shape[:2])


def controlled_block(probabilities, *, constant=False, threshold=.99):
    cfg = MythosConfig(dim=16, n_heads=2, n_kv_heads=1, attn_type="gqa",
                       n_experts=2, n_shared_experts=1, n_experts_per_tok=1,
                       expert_dim=8, lora_rank=2, max_loop_iters=4,
                       act_threshold=threshold)
    block = RecurrentBlock(cfg)
    block.block = ZeroBlock()
    block.lora = ZeroLoRA()
    block.norm = nn.Identity()
    block.injection = KnownStates(constant=constant)
    block.act = FixedProbabilities(probabilities)
    return block


def run_control(block, depth, *, cache=None, e=None):
    if e is None:
        e = torch.zeros(2, 3, 16)
    return block(torch.zeros_like(e), e, torch.empty(0), n_loops=depth, kv_cache=cache)


@pytest.mark.parametrize("depth", [1, 2, 4, 7])
@pytest.mark.parametrize("probability", [0.0, .01, .2])
def test_act_constant_state_retains_unit_mass_at_any_budget(depth, probability):
    block = controlled_block(probability, constant=True)
    output = run_control(block, depth)
    torch.testing.assert_close(output, torch.ones_like(output))


def test_act_forced_last_loop_receives_exact_unspent_mass():
    # States 1,2,3 with weights .1,.1,.8: 2.7, rather than .6.
    block = controlled_block(.1)
    output = run_control(block, 3)
    torch.testing.assert_close(output, torch.full_like(output, 2.7))


def test_act_mixed_tokens_halt_once_and_receive_correct_remainders():
    block = controlled_block([[1.0, .1, .4], [0.0, .99, .25]])
    output = run_control(block, 3)
    expected = torch.tensor([[1., 2.7, 1.8], [3., 1., 2.25]])
    torch.testing.assert_close(output, expected[..., None].expand_as(output))
    assert block.block.calls == 3


@pytest.mark.parametrize("with_cache", [False, True])
def test_act_threshold_and_cached_depth_population_are_preserved(with_cache):
    # .6 + .6 crosses .99 at step 2: weights .6,.4 => state 1.4.
    block = controlled_block(.6)
    cache = {} if with_cache else None
    output = run_control(block, 5, cache=cache)
    torch.testing.assert_close(output, torch.full_like(output, 1.4))
    assert block.block.calls == (5 if with_cache else 2)
    if with_cache:
        assert set(cache) == {f"recurrent_loop_{i}" for i in range(5)}


def test_act_exact_threshold_uses_remainder_instead_of_raw_probability():
    block = controlled_block(.5, threshold=.5)
    output = run_control(block, 4)
    torch.testing.assert_close(output, torch.ones_like(output))
    assert block.block.calls == 1


def test_act_default_depth_also_receives_unspent_mass():
    block = controlled_block(.01, constant=True)
    x = torch.zeros(2, 3, 16)
    torch.testing.assert_close(block(x, x, torch.empty(0)), torch.ones_like(x))


def test_act_backpropagates_normalized_state_and_finite_halting_gradients():
    block = controlled_block(.1)
    block.act = nn.Sequential(nn.Linear(16, 1), nn.Sigmoid(), nn.Flatten(start_dim=1))
    with torch.no_grad():
        block.act[0].weight.zero_()
        block.act[0].bias.fill_(-2)
    e = torch.zeros(2, 3, 16, requires_grad=True)
    output = run_control(block, 3, e=e)
    output.sum().backward()
    torch.testing.assert_close(e.grad, torch.ones_like(e))
    for parameter in block.act.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
    assert bool((block.act[0].bias.grad != 0).all())


@pytest.mark.parametrize("depth", [0, -1, True, 1.5])
def test_act_rejects_budgets_with_no_valid_final_iteration(depth):
    block = controlled_block(.1)
    with pytest.raises(ValueError, match="positive integer"):
        run_control(block, depth)


@pytest.mark.parametrize("attention", ["gqa", "mla"])
def test_actual_model_forward_and_backward_remain_finite(attention):
    torch.manual_seed(17)
    cfg = MythosConfig(vocab_size=32, dim=32, n_heads=4, n_kv_heads=2,
                       max_seq_len=8, max_loop_iters=3, prelude_layers=1,
                       coda_layers=1, attn_type=attention, n_experts=2,
                       n_shared_experts=1, n_experts_per_tok=1, expert_dim=8,
                       lora_rank=2, kv_lora_rank=8, q_lora_rank=8,
                       qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=4)
    model = OpenMythos(cfg)
    with torch.no_grad():
        model.recurrent.act.halt.weight.zero_()
        model.recurrent.act.halt.bias.fill_(-8)
    ids = torch.tensor([[1, 2, 3, 4]])
    logits = model(ids, n_loops=3)
    assert logits.shape == (1, 4, 32)
    assert bool(torch.isfinite(logits).all())
    loss = nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 32), ids[:, 1:].reshape(-1)
    )
    loss.backward()
    assert all(
        bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
        if p.grad is not None
    )
    assert model.embed.weight.grad is not None


# With float64, the existing log-decay floor of -20 does not round to one.
# Its nominal discretization and strict interval are covered separately above.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_lti_saturated_ceiling_has_no_representable_gap_below_one(dtype):
    injection = LTIInjection(1).to(dtype=dtype)
    with torch.no_grad():
        injection.log_A.fill_(-1000)
    diagonal = injection.get_A()
    one = torch.ones_like(diagonal)
    assert bool((diagonal < one).all())
    # Its immediate floating-point successor must be one: no extra decay step.
    assert torch.equal(torch.nextafter(diagonal, one), one)


def test_lti_autocast_preserves_fp32_parameter_and_output_contract():
    injection = LTIInjection(3)
    with torch.no_grad():
        injection.log_A.copy_(torch.tensor([-1000., 0., 1000.]))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        diagonal = injection.get_A()
    assert injection.log_A.dtype == torch.float32
    assert diagonal.dtype == torch.float32
    assert bool(((diagonal > 0) & (diagonal < 1)).all())
    diagonal.sum().backward()
    assert bool(torch.isfinite(injection.log_A.grad).all())
    assert bool(torch.isfinite(injection.log_dt.grad).all())


@pytest.mark.parametrize("threshold", [-1., 0., 1.01, 2., float("inf"),
                                        -float("inf"), float("nan")])
def test_act_invalid_threshold_is_rejected_before_recurrent_work(threshold):
    block = controlled_block(.9, threshold=threshold)
    with pytest.raises(ValueError, match=r"act_threshold.*\(0, 1\]"):
        run_control(block, 3)
    assert block.block.calls == 0


def test_act_revalidates_threshold_after_mutable_config_changes():
    block = controlled_block(.9)
    block.cfg.act_threshold = 2.
    with pytest.raises(ValueError, match="act_threshold"):
        run_control(block, 3)
    assert block.block.calls == 0


@pytest.mark.parametrize("threshold", [1e-12, .99, 1.])
def test_act_valid_threshold_boundaries_preserve_unit_mass(threshold):
    block = controlled_block(.9, constant=True, threshold=threshold)
    result = run_control(block, 3)
    torch.testing.assert_close(result, torch.ones_like(result))
