from unittest.mock import patch
import pytest
from web.intelligence import article_ai, ask_answer, language_name

@pytest.mark.parametrize('code,name',[('en','English'),('es','Spanish'),('ja','Japanese'),('fr','French'),('de','German')])
def test_language_prompts(code,name):
    with patch('web.intelligence.ask_json',return_value={'summary':'text','themes':[]}) as call:
        assert article_ai('article',code)['status']=='ok'
        assert name in call.call_args.args[0]
    with patch('web.intelligence.ask_json',return_value={'answer':'text'}) as call:
        assert ask_answer('question',{},code)=='text'
        assert name in call.call_args.args[0]

def test_invalid_language():
    with pytest.raises(ValueError): language_name('invalid')
