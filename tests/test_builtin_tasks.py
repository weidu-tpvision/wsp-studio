import pytest

from wsp.tasks.builtin import _tool_metric
from wsp.types import Example


@pytest.mark.parametrize(
    ("prediction", "score"),
    [
        ("I could use search_web here.", 0.0),
        ("<start_function_call>call:search_knowledge_base{query:<escape>Tokyo<escape>}<end_function_call>", 0.0),
        ("<start_function_call>call:search_web{}<end_function_call>", 0.0),
        ("<start_function_call>call:search_web{query:<escape>  <escape>}<end_function_call>", 0.0),
        ("<start_function_call>call:search_web{query:<escape>Tokyo<escape>}", 0.0),
        ("<start_function_call>call:search_web{query:<escape>Tokyo<escape>}<end_function_call>", 1.0),
        (
            "<start_function_call>call:search_web{query:<escape>Tokyo, Japan {population}<escape>}"
            "<end_function_call><start_function_response><eos>",
            1.0,
        ),
        (
            "<start_function_call>call:search_web{query:<escape>Tokyo<escape>}<end_function_call>"
            "<start_function_call>call:search_web{query:<escape>Japan<escape>}<end_function_call>",
            0.0,
        ),
    ],
)
def test_functiongemma_scores_one_structured_search_call(prediction, score):
    example = Example(id="routing", input="Find the population of Tokyo.", target="search_web")
    assert _tool_metric(prediction, example.target, example)[0] == score
