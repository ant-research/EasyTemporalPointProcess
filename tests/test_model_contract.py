"""Public model contracts, using tiny CPU batches and real thinning."""
import pytest
import torch

from easy_tpp.model import BaseModel

MODELS = ('NHP', 'THP', 'SAHP', 'AttNHP', 'RMTPP', 'FullyNN',
          'IntensityFree', 'FlexTPP', 'ODETPP', 'S2P2', 'WSMTHP', 'ITHP', 'PromptNHP')
CHECKS = ('train_step', 'causality', 'path_agreement', 'padding', 'one_step', 'multi_step', 'determinism')


@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('check', CHECKS)
def test_model_contract(name, check, model_config_factory, contract_batch, contract_cpu):
    torch.manual_seed(71)
    model = BaseModel.generate_model_from_config(model_config_factory(name))
    batch = contract_batch
    if check == 'train_step':
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss, count = model.loglike_loss(**batch)
        assert loss.ndim == 0 and torch.isfinite(loss)
        assert isinstance(count, int) and count == int(batch['seq_non_pad_mask'][:, 1:].sum())
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        optimizer.step()
        return
    model.eval()
    if check == 'causality':
        # Use unpadded histories so the perturbed last event is real in every row.
        inputs = [batch[key][:, :5].clone() for key in
                  ('time_seqs', 'time_delta_seqs', 'type_seqs')]
        offsets = torch.full((2, 5, 3), .15)
        before = model.compute_intensities_at_sample_times(*inputs, offsets)
        inputs[0][:, -1] += 2.
        inputs[1][:, -1] += 2.
        inputs[2][:, -1] = (inputs[2][:, -1] + 1) % 3
        after = model.compute_intensities_at_sample_times(*inputs, offsets)
        assert before.shape == after.shape == (2, 5, 3, 3)
        assert torch.isfinite(before).all() and torch.isfinite(after).all()
        torch.testing.assert_close(before[:, :-1], after[:, :-1], rtol=1e-5, atol=1e-6)
    elif check == 'path_agreement':
        # Compare both query paths on the same unpadded history and offsets.
        inputs = [batch[key][:, :5].clone() for key in
                  ('time_seqs', 'time_delta_seqs', 'type_seqs')]
        offsets_last = inputs[0].new_tensor([.15, .4, .9])[None, None, :].expand(
            inputs[0].shape[0], 1, -1)
        offsets_full = offsets_last.expand(-1, 5, -1)
        torch.manual_seed(17)
        full = model.compute_intensities_at_sample_times(*inputs, offsets_full)
        torch.manual_seed(17)
        last = model.compute_intensities_at_sample_times(
            *inputs, offsets_last, compute_last_step_only=True)
        torch.testing.assert_close(full[:, -1], last[:, -1], rtol=1e-5, atol=1e-6)
    elif check in ('padding', 'determinism'):
        altered = {k: v.clone() for k, v in batch.items()}
        if check == 'padding':
            for key in ('time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask'):
                value = 3 if key == 'type_seqs' else 0
                altered[key] = torch.cat((batch[key], batch[key].new_full((2, 2), value)), dim=1)
            length = altered['type_seqs'].shape[1]
            altered['attention_mask'] = (torch.ones(length, length, dtype=torch.bool).triu(1)[None]
                                         | ~altered['seq_non_pad_mask'][:, None, :])
        torch.manual_seed(17)
        first, n_first = model.loglike_loss(**batch)
        torch.manual_seed(17)
        second, n_second = model.loglike_loss(**altered)
        assert n_first == n_second
        assert torch.isfinite(first) and torch.isfinite(second)
        torch.testing.assert_close(first, second, rtol=1e-5 if check == 'padding' else 0,
                                   atol=1e-6 if check == 'padding' else 0)
    else:
        # FullyNN internally enables the gradients needed for its hazard derivative.
        with torch.no_grad():
            result = (model.predict_one_step_at_every_event(**batch) if check == 'one_step'
                      else model.predict_multi_step_since_last_event(**batch))
        shape = (2, batch['type_seqs'].shape[1] - 1) if check == 'one_step' else (2, 2)
        assert len(result) == (2 if check == 'one_step' else 4)
        # A defective next-event distribution (FullyNN's saturated hazard) may
        # terminate generated streams: NaN dtimes with pad types, FullyNN only.
        terminated = torch.zeros(shape, dtype=torch.bool)
        if check == 'multi_step' and name == 'FullyNN':
            terminated = torch.isnan(result[0])
            assert torch.equal(terminated, result[1] == model.pad_token_id)
        for tensor in result:
            assert tensor.shape == shape
        assert torch.isfinite(result[0][~terminated]).all()
        assert all(torch.isfinite(t).all() for t in result[1:])
        assert (result[0][~terminated] >= 0).all()
        assert ((result[1][~terminated] >= 0) & (result[1][~terminated] < 3)).all()
        if check == 'multi_step':
            for row, length in enumerate(batch['seq_non_pad_mask'].sum(-1).tolist()):
                torch.testing.assert_close(result[2][row], batch['time_delta_seqs'][row, length-2:length])
                torch.testing.assert_close(result[3][row], batch['type_seqs'][row, length-2:length])


@pytest.mark.parametrize('power', [0, 2], ids=['constant', 'quadratic'])
@pytest.mark.parametrize('mc', [False, True], ids=['trapezoid', 'mc'])
def test_analytic_compensator(power, mc, model_config_factory, contract_cpu):
    config = model_config_factory('NHP')
    config.use_mc_samples = mc
    config.loss_integral_num_sample_per_step = 4096 if mc else 129
    model = BaseModel(config)
    intervals = torch.tensor([[.3, .8, 1.4]])
    exact = intervals.pow(power + 1) / (power + 1)
    estimates = []
    for seed in range(12 if mc else 1):
        torch.manual_seed(seed)
        offsets = model.make_dtime_loss_samples(intervals)
        _, compensator, _ = model.compute_loglikelihood(
            intervals, torch.ones(1, 3, 3),
            (offsets.pow(power) / 3).unsqueeze(-1).expand(-1, -1, -1, 3),
            torch.ones_like(intervals, dtype=torch.bool), torch.zeros_like(intervals, dtype=torch.long))
        estimates.append(compensator)
    torch.testing.assert_close(torch.stack(estimates).mean(0), exact,
                               rtol=.03 if mc else 0, atol=0 if mc else 1e-3)
