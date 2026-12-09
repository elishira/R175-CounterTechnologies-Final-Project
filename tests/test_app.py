"""Drive the real Streamlit app end to end with a fake model and the synthetic store."""

import os

import pytest
from streamlit.testing.v1 import AppTest

from data_prep import build_store
from tests.test_build_store import make_raw

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("appdata")
    make_raw(str(tmp / "raw"))
    build_store.build(str(tmp / "raw"), str(tmp / "out"), str(tmp / "w.duckdb"), memory_limit="1GB")
    return str(tmp / "out")


def new_app(data_dir, password="pw"):
    at = AppTest.from_file(APP, default_timeout=30)
    at.secrets["LOCAL_DATA_DIR"] = data_dir
    at.secrets["FAKE_LLM"] = "1"
    if password:
        at.secrets["APP_PASSWORD"] = password
    return at


def test_password_gate(data_dir):
    at = new_app(data_dir).run()
    assert not at.exception
    assert len(at.text_input) == 1 and "Review Match" in at.title[0].value
    at.text_input[0].set_value("wrong").run()
    assert at.error and "isn't right" in at.error[0].value
    at.text_input(key="password_input").set_value("pw").run()
    assert any("Search for a book" in t.label for t in at.text_input)


def test_search_read_and_rescore(data_dir):
    at = new_app(data_dir, password=None).run()
    assert not at.exception

    at.text_input(key="query").set_value("wuther").run()
    assert any("Wuthering Heights" in m.value for m in at.markdown)
    at.button(key="open_1").click().run()
    assert any("Wuthering Heights" in m.value for m in at.markdown)
    assert at.info  # prompt to add characteristics

    # Two characteristics in the reader's own words; the fake model finds the word "review".
    for text in ("Review quality", "Word games"):
        at.text_input(key="new_char").input(text)
        at.button(key="add_char").click().run()
    rows = at.session_state.rows
    assert len(rows) == 2, "each Add adds exactly one characteristic"
    assert at.text_input(key="new_char").value == ""
    at.select_slider(key=f"weight_{rows[0]}").set_value(2).run()
    at.select_slider(key=f"weight_{rows[1]}").set_value(-1).run()
    assert at.info, "nothing applies until Save"
    at.button(key="save").click().run()

    read = [b for b in at.button if "Read the reviews" in b.label]
    assert read, "should offer to read the reviews"
    assert [m.label for m in at.metric] == ["Goodreads average"], "no match before reading"
    read[0].click().run()
    assert not at.exception and not at.error
    labels = [m.label for m in at.metric]
    assert labels[:3] == ["Goodreads average", "Your match", "Evidence for you"]
    assert at.metric[2].value.startswith("50 ↑")
    match_liked = float(at.metric[1].value.split()[0])
    assert not [b for b in at.button if "Read the reviews" in b.label]
    assert any("Raises your match" in h.value for h in at.subheader)

    # Flipping a weight re-scores without reading again.
    at.select_slider(key=f"weight_{rows[0]}").set_value(-2).run()
    assert float(at.metric[1].value.split()[0]) == match_liked, "unsaved edits don't move the match"
    assert at.button(key="save").label == "Save"
    at.button(key="save").click().run()
    assert not [b for b in at.button if "Read the reviews" in b.label]
    assert float(at.metric[1].value.split()[0]) < match_liked

    # Back to search keeps the query.
    # Back to search sits at the top of the page, above the title, and keeps the query.
    assert at.main.button[0].key == "back"
    at.button(key="back").click().run()
    assert at.text_input(key="query").value == "wuther"
    assert not [b for b in at.button if b.key == "back"]


def test_build_from_scratch_and_clear(data_dir):
    at = new_app(data_dir, password=None).run()
    assert at.session_state.rows == []
    assert not [b for b in at.button if b.key == "clear_all"], "nothing to clear yet"
    at.text_input(key="new_char").input("Witty dialogue")
    at.button(key="add_char").click().run()
    rows = at.session_state.rows
    assert [at.session_state[f"text_{r}"] for r in rows] == ["Witty dialogue"]
    assert at.session_state[f"weight_{rows[0]}"] == 1
    at.button(key="clear_all").click().run()
    assert at.session_state.rows == []
    assert not at.exception


def test_save_keeps_the_list_in_the_address(data_dir):
    at = new_app(data_dir, password=None).run()
    assert not [b for b in at.button if b.key == "save"]
    at.text_input(key="new_char").input("Witty dialogue")
    at.button(key="add_char").click().run()
    assert at.button(key="save").label == "Save" and not at.button(key="save").disabled
    at.button(key="save").click().run()
    assert at.session_state.applied == [("Witty dialogue", 1)]
    assert at.query_params["c"] in ('[["Witty dialogue",1]]', ['[["Witty dialogue",1]]'])
    assert at.button(key="save").label == "Saved ✓" and at.button(key="save").disabled

    # Editing a characteristic is a draft until saved again.
    row = at.session_state.rows[0]
    at.text_input(key=f"text_{row}").set_value("Sharp dialogue").run()
    assert at.button(key="save").label == "Save"
    assert at.session_state.applied == [("Witty dialogue", 1)]

    # A fresh visit to the saved address starts with the list.
    again = new_app(data_dir, password=None)
    again.query_params["c"] = '[["Witty dialogue",1],["Bleak ending",-2]]'
    again.run()
    assert [(again.session_state[f"text_{r}"], again.session_state[f"weight_{r}"])
            for r in again.session_state.rows] == [("Witty dialogue", 1), ("Bleak ending", -2)]
    assert not again.exception

    # A broken address is ignored rather than crashing the app.
    broken = new_app(data_dir, password=None)
    broken.query_params["c"] = "not json"
    broken.run()
    assert broken.session_state.rows == [] and not broken.exception
