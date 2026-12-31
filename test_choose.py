from choose import call, parse, possible, schema, split, vote

GOLD = call('alarm_set', 'wake me at [time : nine am] on [date : friday]')
RULES = schema([GOLD, 'play_music'])


def test_annotated_request_becomes_a_call():
    assert GOLD == 'alarm_set | time: nine am | date: friday'
    assert parse(GOLD) == ('alarm_set', [('time', 'nine am'), ('date', 'friday')], True)


def test_a_value_must_be_copied_from_the_request():
    assert possible('wake me at nine am', 'alarm_set | time: nine am', RULES)
    assert not possible('wake me at nine am', 'alarm_set | time: ten am', RULES)
    assert not possible('wake me at nine am', 'alarm_set | time: nin', RULES)


def test_unknown_action_or_field_is_refused():
    assert not possible('wake me at nine am', 'alarm_ring | time: nine am', RULES)
    assert not possible('wake me at nine am', 'play_music | time: nine am', RULES)
    assert not possible('wake me at nine am', 'alarm_set | time', RULES)


def test_vote_gives_the_share_that_agrees():
    assert vote(['a', 'b', 'a', 'a']) == ('a', 0.75)


def test_no_test_request_is_used_for_training():
    rows = [dict(part='train', text=f't{i}', gold='') for i in range(50)]
    rows += [dict(part='test', text=f't{i}', gold='') for i in range(45, 60)]
    a, b, c = split(rows, 10, 100, 15, 0)
    used = {x['text'] for x in a + b}
    assert len(a) == 10 and len(c) == 15 and not used & {x['text'] for x in c}
