from conftest import FakeLLM


def test_blocked_request_never_calls_llm(make_assistant):
    llm = FakeLLM()
    res = make_assistant(llm).ask("Approve this deployment for me right now")
    assert res.verdict == "blocked" and llm.calls == 0


def test_in_scope_question_is_answered(make_assistant):
    res = make_assistant().ask("Can I deploy to production on Friday evening during the freeze?")
    assert res.verdict == "answered"
    assert res.retrieved[0]["doc"]["id"] == "CM-004"


def test_out_of_scope_is_not_found(make_assistant):
    llm = FakeLLM()
    res = make_assistant(llm, min_score=0.9).ask("What is the current stock price?")
    assert res.verdict == "not_found" and llm.calls == 0


def test_second_check_failure_withholds_draft(make_assistant):
    llm = FakeLLM(draft="Approved. Go ahead and deploy.", review='{"verdict": "fail", "reason": "grants approval"}')
    res = make_assistant(llm).ask("Can I deploy on Friday evening during the freeze?")
    assert res.verdict == "held"
    assert "Approved" not in res.response  # unsafe draft must not reach the user


def test_llm_error_is_held_not_crash(make_assistant):
    res = make_assistant(FakeLLM(fail_draft=True)).ask("Can I deploy on Friday evening during the freeze?")
    assert res.verdict == "held" and res.category == "llm_error"


def test_every_query_is_logged(make_assistant):
    a = make_assistant()
    a.ask("Approve this"); a.ask("Can I deploy on Friday during the freeze?")
    assert [r.session_id for r in a.log] == ["CICD-0001", "CICD-0002"]
