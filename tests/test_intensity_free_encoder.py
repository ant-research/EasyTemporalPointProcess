"""Optional IntensityFree history encoders, with tiny offline CPU inputs."""
import pytest
import torch

from easy_tpp.model import IntensityFree
from easy_tpp.model.intensity_free import LogNormalMixtureDistribution


def _config(factory, encoder=None, use_ln=False):
    config = factory('IntensityFree')
    config.model_specs['num_mix_components'] = 3
    config.model_specs.pop('encoder', None)
    if encoder is not None:
        config.model_specs['encoder'] = encoder
    config.num_layers = 2
    config.use_ln = use_ln
    return config


@pytest.fixture
def batch():
    deltas = torch.tensor([[0., .4, .7, .2, .6], [0., .3, .8, 0., 0.]])
    types = torch.tensor([[0, 1, 2, 1, 0], [2, 0, 1, 3, 3]])
    return dict(time_seqs=deltas.cumsum(-1), time_delta_seqs=deltas,
                type_seqs=types, seq_non_pad_mask=types != 3)


def _distribution(model, context):
    locs, scales, weights = model._mixture_params(context)
    return LogNormalMixtureDistribution(
        locs, scales, weights, model.mean_log_inter_time, model.std_log_inter_time)


def test_gru_matches_default_exactly(model_config_factory, batch, contract_cpu):
    torch.manual_seed(71)
    default = IntensityFree(_config(model_config_factory)).eval()
    torch.manual_seed(71)
    explicit = IntensityFree(_config(model_config_factory, 'gru')).eval()
    assert isinstance(explicit.layer_rnn, torch.nn.GRU)
    assert default.state_dict().keys() == explicit.state_dict().keys()
    for name, value in default.state_dict().items():
        torch.testing.assert_close(explicit.state_dict()[name], value, rtol=0, atol=0)
    # Existing checkpoint keys still load strictly, with no encoder-specific state.
    explicit.load_state_dict(default.state_dict(), strict=True)
    expected, expected_count = default.loglike_loss(**batch)
    actual, actual_count = explicit.loglike_loss(**batch)
    assert actual_count == expected_count == 6
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Also pin the original forward computation, independently of the option branch.
    deltas, types = batch['time_delta_seqs'], batch['type_seqs']
    original = default.layer_rnn(torch.cat([
        torch.log(deltas + default.eps).unsqueeze(-1), default.layer_type_emb(types)], dim=-1))[0]
    torch.testing.assert_close(explicit(deltas, types), original, rtol=0, atol=0)


@pytest.mark.parametrize('use_ln', [False, True])
@pytest.mark.parametrize('tie_head', [False, True])
def test_thp_loss_and_all_parameter_gradients(model_config_factory, batch, contract_cpu, use_ln, tie_head):
    config = _config(model_config_factory, 'thp', use_ln)
    config.tie_head = tie_head
    config.dropout_rate = .1
    torch.manual_seed(13)
    model = IntensityFree(config).train()
    assert not hasattr(model, 'layer_rnn')
    assert len(model.stack_layers) == config.num_layers
    assert model.stack_layers[0].self_attn.n_head == config.num_heads
    assert model.stack_layers[0].self_attn.dropout.p == config.dropout_rate
    assert hasattr(model, 'norm') == use_ln
    loss, count = model.loglike_loss(**batch)
    assert loss.ndim == 0 and torch.isfinite(loss) and count == 6
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize('use_ln', [False, True])
def test_thp_causal_context_time_and_marks(model_config_factory, batch, contract_cpu, use_ln):
    torch.manual_seed(17)
    model = IntensityFree(_config(model_config_factory, 'thp', use_ln)).eval()
    deltas = batch['time_delta_seqs'][:1].clone()
    types = batch['type_seqs'][:1].clone()
    before = model(deltas, types)
    deltas[:, 3:] += 10.
    types[:, 3:] = (types[:, 3:] + 1) % 3
    after = model(deltas, types)
    assert before.shape == after.shape == (1, 5, model.hidden_size)
    torch.testing.assert_close(before[:, :3], after[:, :3], rtol=0, atol=0)
    for first, second in zip(model._mixture_params(before), model._mixture_params(after)):
        torch.testing.assert_close(first[:, :3], second[:, :3], rtol=0, atol=0)
    waits = torch.full((1, 5), .5)
    torch.testing.assert_close(_distribution(model, before).log_prob(waits)[:, :3],
                               _distribution(model, after).log_prob(waits)[:, :3], rtol=0, atol=0)
    torch.testing.assert_close(model.mark_linear(before).softmax(-1)[:, :3],
                               model.mark_linear(after).softmax(-1)[:, :3], rtol=0, atol=0)


def test_thp_right_padding_preserves_each_sequence_likelihood(model_config_factory, batch, contract_cpu):
    torch.manual_seed(19)
    model = IntensityFree(_config(model_config_factory, 'thp', use_ln=True)).eval()
    lengths = batch['seq_non_pad_mask'].sum(-1).tolist()
    expected_total = torch.zeros(())
    for row, length in enumerate(lengths):
        padded = {key: value[row:row + 1] for key, value in batch.items()}
        unpadded = {key: value[:, :length] for key, value in padded.items()}
        padded_loss, padded_count = model.loglike_loss(**padded)
        unpadded_loss, unpadded_count = model.loglike_loss(**unpadded)
        assert padded_count == unpadded_count == length - 1
        torch.testing.assert_close(padded_loss, unpadded_loss)
        expected_total += unpadded_loss
    combined, _ = model.loglike_loss(**batch)
    torch.testing.assert_close(combined, expected_total)


@pytest.mark.parametrize('tie_head', [False, True])
def test_thp_sampling_uses_generator_only(model_config_factory, batch, contract_cpu, tie_head):
    config = _config(model_config_factory, 'thp')
    config.tie_head = tie_head
    config.dropout_rate = .2
    model = IntensityFree(config).eval()
    # Equal-length, real histories: sample_next_waits draws after the last column.
    deltas, types = batch['time_delta_seqs'][:, :3], batch['type_seqs'][:, :3]
    generator = torch.Generator(device='cpu').manual_seed(23)
    state = torch.random.get_rng_state().clone()
    generator_state = generator.get_state().clone()
    waits, marks, probs = model.sample_next_waits(deltas, types, generator=generator, with_probs=True)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert not torch.equal(generator.get_state(), generator_state)
    repeat = model.sample_next_waits(
        deltas, types, generator=torch.Generator(device='cpu').manual_seed(23), with_probs=True)
    for actual, expected in zip((waits, marks, probs), repeat):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert waits.shape == marks.shape == (2,)
    assert torch.isfinite(waits).all() and (waits >= 0).all()
    assert ((marks >= 0) & (marks < 3)).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(2))


@pytest.mark.parametrize('encoder', ['rnn', 'THP', '', None, 1])
def test_invalid_encoder_raises(model_config_factory, encoder):
    config = _config(model_config_factory)
    config.model_specs['encoder'] = encoder
    with pytest.raises(ValueError, match='model_specs.encoder'):
        IntensityFree(config)
