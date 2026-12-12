from support import handoff as handoff_module
from support.handoff import HandoffQueue


def test_summary_has_what_an_agent_needs(assistant):
    first = assistant.ask("How do I turn on 2FA?")
    reply = assistant.ask("I lost my phone and my backup codes", first.session_id)
    summary = reply.handoff.summary
    assert "Reason: Account access" in summary
    assert "Latest question: I lost my phone" in summary
    assert "How do I turn on 2FA?" in summary            # earlier context
    assert "Suggested next step" in summary


def test_messages_after_handoff_are_kept_on_the_ticket(assistant):
    reply = assistant.ask("Can I talk to a human?")
    follow_up = assistant.ask("It's about invoice INV-0042", reply.session_id)
    assert reply.handoff.ticket in follow_up.text
    row = assistant.queue.conn.execute("SELECT transcript FROM handoffs").fetchone()
    assert "INV-0042" in row[0]


def test_ticket_numbers_increase(tmp_path):
    from support.models import Session

    queue = HandoffQueue(str(tmp_path / "h.db"))
    a = queue.create(Session("s1"), "not_in_docs", "x")
    b = queue.create(Session("s2"), "legal", "y")
    assert (a.ticket, b.ticket) == ("H-0001", "H-0002")
    assert [t["ticket"] for t in queue.open_tickets()] == ["H-0001", "H-0002"]


def test_failed_notification_does_not_break_the_reply(assistant, monkeypatch):
    def boom(url, payload):
        raise OSError("network down")

    monkeypatch.setattr(handoff_module, "_post", boom)
    assistant.settings.webhook_url = "https://hooks.example.com/x"
    reply = assistant.ask("I want a refund")
    assert reply.handoff is not None
