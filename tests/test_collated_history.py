"""Raw and collated group histories must condition on the same events (#260)."""
from dataclasses import fields

import pytest
import torch

from easy_tpp.config_factory import DataSpecConfig
from easy_tpp.model import BaseModel
from easy_tpp.model.forecast import _parse_history
from easy_tpp.preprocess.data_collator import TPPDataCollator
from easy_tpp.preprocess.event_tokenizer import EventTokenizer


@pytest.mark.parametrize('structured', [False, True])
@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('length,max_length', [(2, 4), (2, 2), (1, 3)])
def test_collated_group_history(structured, side, length, max_length,
                                model_config_factory, contract_cpu):
    config = model_config_factory('NHP')
    config.set_marks = True
    config.structured_marks = structured
    config.structured = dict(num_subjects=4, num_objects=5, num_predicates=3)
    torch.manual_seed(260)
    model = BaseModel.generate_model_from_config(config).cpu().eval()
    # Repeated members, unequal group widths, and distinct subjects/objects
    # exercise both event padding and padding within each group.
    triples = [[(0, 1, 2), (0, 1, 2), (2, 3, 0)], [(1, 0, 4)]][:length]
    groups = [[e[0] for e in group] for group in triples]
    times = [0., 1.][:length]
    raw = dict(times=times, types=triples if structured else groups)
    feature = dict(time_seqs=times, time_delta_seqs=times,
                   type_seqs=[min(group) for group in groups])
    if structured:
        for index, name in enumerate(('predicate', 'subject', 'object')):
            feature[name + '_seqs'] = [[e[index] for e in group] for group in triples]
    else:
        feature['type_set_seqs'] = groups
    specs = DataSpecConfig(num_event_types=3, pad_token_id=3, padding_side=side,
                           dim_subject=4, dim_object=5, dim_predicate=3)
    collate = TPPDataCollator(EventTokenizer(specs), padding='max_length', max_length=max_length)
    batch = dict(collate([feature]))
    # Check every parsed field too: equal summaries alone could hide a dropped
    # member or incorrectly paired structured fields.
    parsed_raw = _parse_history(model, raw, 1.5, set_mode=True)
    parsed_batch = _parse_history(model, batch, 1.5, set_mode=True)
    for a, b in zip(parsed_raw[3:], parsed_batch[3:]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    args = dict(t0=1.5, horizon=.5, num_paths=4, seed=260)
    expected = model.forecast(raw, **args)
    actual = model.forecast(batch, **args)
    for field in fields(expected):
        a, b = getattr(expected, field.name), getattr(actual, field.name)
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            assert a == b

    for method in ('importance', 'naive'):
        queries = ((model.hitting_probability, ([0],)),
                   (model.a_before_b_probability, ([0], [2])))
        for query, targets in queries:
            if structured:
                # Structured group queries are explicitly unsupported today.
                for history in (raw, batch):
                    with pytest.raises(NotImplementedError, match='groups of structured events'):
                        query(history, 1.5, .5, *targets, num_paths=4, method=method, seed=260)
            else:
                kwargs = dict(num_paths=4, num_nodes=4, method=method, seed=260)
                assert query(raw, 1.5, .5, *targets, **kwargs) == query(batch, 1.5, .5, *targets, **kwargs)
