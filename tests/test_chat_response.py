from unittest.mock import patch
import pytest
from web.intelligence import ask_answer, ANSWER_SCHEMA

@pytest.mark.parametrize('answer', ['English answer', 'Respuesta en español', '日本語の回答'])
def test_answer(answer):
    with patch('web.intelligence.ask_json', return_value={'answer': answer}) as call:
        assert ask_answer('Question', {}) == answer
        assert call.call_args.kwargs['schema'] == ANSWER_SCHEMA

@pytest.mark.parametrize('invalid', [{'respuesta':'texto'}, {'answer':''}, {'answer':[]}, {}])
def test_retry(invalid):
    with patch('web.intelligence.ask_json', side_effect=[invalid, {'answer':'Corrected'}]) as call:
        assert ask_answer('Question', {}) == 'Corrected'
        assert call.call_count == 2

def test_invalid_twice():
    with patch('web.intelligence.ask_json', return_value={}):
        with pytest.raises(ValueError, match='invalid chat response twice'):
            ask_answer('Question', {})

def test_invalid_json_retry():
    with patch('web.intelligence.ask_json', side_effect=[ValueError('invalid JSON'), {'answer':'Corrected'}]):
        assert ask_answer('Question', {}) == 'Corrected'
