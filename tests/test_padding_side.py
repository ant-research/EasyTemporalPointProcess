"""Models do not depend on the padding side (#175)."""
import numpy as np
import pytest
import torch

from easy_tpp.model import BaseModel
from easy_tpp.model import basemodel
from tests.test_structured_events_data import make_loader, specs, write_json

MODELS = ('NHP', 'THP', 'SAHP', 'AttNHP', 'RMTPP', 'FullyNN',
          'IntensityFree', 'FlexTPP', 'ODETPP', 'S2P2', 'WSMTHP', 'ITHP', 'PromptNHP')
LENGTHS = (8, 5, 3)
NUM_S, NUM_O, NUM_P = 4, 5, 3
DIMS = dict(dim_subject=NUM_S, dim_object=NUM_O, dim_predicate=NUM_P)
KEYS = ('time_seqs', 'time_delta_seqs', 'type_seqs', 'seq_non_pad_mask', 'attention_mask')

# IntensityFree predicts times by sampling its mixture (no quadrature); its types are deterministic.
MONTE_CARLO_TIMES = ('IntensityFree', 'FlexTPP')


@pytest.fixture(autouse=True)
def _offline(local_datasets):
    yield


def make_records(structured=False):
    rng = np.random.RandomState(0)
    records = []
    for n in LENGTHS:
        gaps = rng.uniform(0.2, 1.0, n)
        gaps[0] = 0.
        record = {'dim_process': NUM_P, 'seq_len': n,
                  'time_since_start': np.cumsum(gaps).tolist(),
                  'time_since_last_event': gaps.tolist(),
                  'type_event': rng.randint(0, NUM_P, n).tolist()}
        if structured:
            record.update(predicate=record['type_event'],
                          subject=rng.randint(0, NUM_S, n).tolist(),
                          object=rng.randint(0, NUM_O, n).tolist())
        records.append(record)
    return records


def batches(tmp_path, structured=False):
    write_json(tmp_path, make_records(structured))
    extra = dict(DIMS, mark_projection='predicate') if structured else {}
    out = {}
    for side in ('right', 'left'):
        loader = make_loader(tmp_path, specs(padding_side=side, **extra), batch_size=3)
        out[side] = dict(next(iter(loader.get_loader('train'))))
    assert out['right']['seq_non_pad_mask'][:, 0].all()
    assert not out['left']['seq_non_pad_mask'][:, 0].all()
    return out['right'], out['left']


def build(factory, name, structured=False):
    config = factory(name)
    if structured:
        config.structured_marks = True
        config.structured = dict(num_subjects=NUM_S, num_objects=NUM_O, num_predicates=NUM_P)
    torch.manual_seed(3)
    return BaseModel.generate_model_from_config(config).eval()


def loss_of(model, batch):
    torch.manual_seed(11)
    with torch.no_grad():
        loss, count = model.loglike_loss(**batch)
    return float(loss), int(count), dict(getattr(model, 'last_loss_parts', {}) or {})


def test_left_alignment_reproduces_the_right_padded_batch(tmp_path):
    right, left = batches(tmp_path, structured=True)
    lead = basemodel._leading_pads(left)
    assert lead.tolist() == [0, 3, 5]
    aligned = basemodel._left_align(dict(left), lead)
    mask = right['seq_non_pad_mask']
    assert torch.equal(aligned['seq_non_pad_mask'], mask)
    assert torch.equal(aligned['attention_mask'], right['attention_mask'])
    assert torch.equal(aligned['type_seqs'], right['type_seqs'])
    for key in ('time_seqs', 'time_delta_seqs', 'subject_seqs', 'predicate_seqs', 'object_seqs'):
        assert torch.equal(aligned[key][mask], right[key][mask]), key


def test_right_padded_and_unpadded_batches_are_untouched(tmp_path):
    right, left = batches(tmp_path)
    assert basemodel._leading_pads(right) is None
    unpadded = {k: v[:1, :8] for k, v in right.items()}
    assert basemodel._leading_pads(unpadded) is None
    seen = []

    def spy(self, *args, **kwargs):
        seen.append((args, kwargs))
        return 0
    wrapped = basemodel._padding_invariant(spy, restore=True)
    wrapped(None, right)
    wrapped(None, **right)
    assert seen[0][0][0] is right
    assert all(seen[1][1][k] is right[k] for k in right)
    wrapped(None, left)
    assert seen[2][0][0] is not left and torch.equal(seen[2][0][0]['seq_non_pad_mask'],
                                                     right['seq_non_pad_mask'])


@pytest.mark.parametrize('name', MODELS)
def test_loss_does_not_depend_on_padding_side(name, model_config_factory, tmp_path):
    right, left = batches(tmp_path)
    model = build(model_config_factory, name)
    loss_r, count_r, _ = loss_of(model, right)
    loss_l, count_l, _ = loss_of(model, left)
    assert count_r == count_l == 13
    assert loss_l == pytest.approx(loss_r, rel=1e-5)
    # the batch is passed positionally and as keywords alike
    torch.manual_seed(11)
    with torch.no_grad():
        assert float(model.loglike_loss(left)[0]) == pytest.approx(loss_r, rel=1e-5)


@pytest.mark.parametrize('name', MODELS)
def test_one_step_prediction_does_not_depend_on_padding_side(name, model_config_factory, tmp_path):
    right, left = batches(tmp_path)
    model = build(model_config_factory, name)
    model.gen_config.one_step_predictor = 'quadrature'
    with torch.no_grad():
        out_r = model.predict_one_step_at_every_event(**right)
        out_l = model.predict_one_step_at_every_event(**left)
    length = right['type_seqs'].size(1)
    for a, b in zip(out_r, out_l):
        assert a.shape == b.shape == (3, length - 1)
    for row, n in enumerate(LENGTHS):
        for index, (a, b) in enumerate(zip(out_r, out_l)):
            if index == 0 and name in MONTE_CARLO_TIMES:
                continue  # predicted times are Monte Carlo means: moved positions draw other samples
            torch.testing.assert_close(b[row, length - n:length - 1].float(), a[row, :n - 1].float(),
                                       rtol=1e-4, atol=1e-5)
            assert (b[row, :length - n] == 0).all()  # no prediction at leading pads


@pytest.mark.parametrize('name', ('NHP', 'THP', 'RMTPP', 'SAHP', 'AttNHP', 'ODETPP', 'WSMTHP', 'ITHP',
                                  'FullyNN', 'IntensityFree'))
def test_structured_marks_do_not_depend_on_padding_side(name, model_config_factory, tmp_path):
    right, left = batches(tmp_path, structured=True)
    model = build(model_config_factory, name, structured=True)
    loss_r, count_r, parts_r = loss_of(model, right)
    loss_l, count_l, parts_l = loss_of(model, left)
    assert count_r == count_l == 13
    assert loss_l == pytest.approx(loss_r, rel=1e-5)
    for key in ('subject', 'object'):
        assert parts_l[key] == pytest.approx(parts_r[key], rel=1e-5), key
    model.gen_config.one_step_predictor = 'quadrature'
    with torch.no_grad():
        out_r = model.predict_one_step_at_every_event(**right)
        out_l = model.predict_one_step_at_every_event(**left)
    length = right['type_seqs'].size(1)
    assert len(out_r) == len(out_l) == 4
    for row, n in enumerate(LENGTHS):
        for index, (a, b) in enumerate(zip(out_r, out_l)):
            if index == 0 and name in MONTE_CARLO_TIMES:
                continue
            torch.testing.assert_close(b[row, length - n:length - 1].float(), a[row, :n - 1].float(),
                                       rtol=1e-4, atol=1e-5)


def test_debug_hooks_and_score_mask_work_on_left_padded_batches(model_config_factory, tmp_path):
    right, left = batches(tmp_path)
    for batch in (right, left):
        mask = batch['seq_non_pad_mask']
        score = torch.zeros_like(mask)
        score[mask] = torch.tensor([i >= 1 for n in LENGTHS for i in range(n)])
        batch['score_mask'] = score
    model = build(model_config_factory, 'THP')
    model.enable_nonfinite_debug()
    loss_r, count_r, _ = loss_of(model, right)
    loss_l, count_l, _ = loss_of(model, left)
    assert count_r == count_l
    assert loss_l == pytest.approx(loss_r, rel=1e-5)
