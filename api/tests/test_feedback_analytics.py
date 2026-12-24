import pytest
from posthog import Posthog

from app.utils import posthog_client
from app.utils.settings import Settings
from tests.feedback_fake import FakeFeedbackDatabase
from tests.feedback_test_support import (
    OWNER_ID,
    auth_headers,
    make_client,
    seed_owned_response,
)


def test_feedback_events_join_by_response_without_authenticated_identity(monkeypatch):
    events = []

    def before_send(event):
        events.append(event)

    # Exercise SDK enrichment as well as our wrapper, with network sending disabled.
    sdk = Posthog("test-project", send=False, before_send=before_send)
    monkeypatch.setattr(posthog_client._state, "client", sdk)
    db = FakeFeedbackDatabase()
    client = make_client(db)
    _, response_id = seed_owned_response(db)
    payload = {
        "client": "web",
        "feedback_type": "like",
        "response_id": str(response_id),
        "user_id": OWNER_ID,
    }
    assert (
        client.post("/chat/feedback", headers=auth_headers(), json=payload).status_code
        == 200
    )
    assert (
        client.request(
            "DELETE",
            "/chat/feedback",
            headers=auth_headers(),
            json={
                "client": "web",
                "response_id": str(response_id),
                "user_id": OWNER_ID,
            },
        ).status_code
        == 200
    )
    feedback_events = [
        event for event in events if event["event"].startswith("chat_feedback")
    ]
    assert len(feedback_events) == 2
    assert OWNER_ID not in repr(events)
    for event in feedback_events:
        assert event["distinct_id"] == "feedback"
        assert event["properties"]["response_id"] == str(response_id)
        assert event["properties"]["$process_person_profile"] is False
        assert OWNER_ID not in repr(event)
        assert "Server answer" not in repr(event)
        assert "Server question" not in repr(event)
    (feedback_event,) = [e for e in feedback_events if e["event"] == "chat_feedback"]
    assert feedback_event["properties"]["$ai_trace_id"] == str(response_id)
    sdk.shutdown()


def test_feedback_survey_answers_share_a_submission_when_the_vote_changes(monkeypatch):
    events: list[dict] = []
    monkeypatch.setattr(
        posthog_client._state,
        "client",
        sdk := Posthog("test-project", send=False, before_send=events.append),
    )
    db = FakeFeedbackDatabase()
    client = make_client(db)
    # Creating the app applies its own settings, which leave the survey off.
    monkeypatch.setattr(posthog_client._state, "feedback_survey", ("survey", "thumbs"))
    _, response_id = seed_owned_response(db)
    for feedback_type in ("like", "dislike"):
        response = client.post(
            "/chat/feedback",
            headers=auth_headers(),
            json={
                "client": "web",
                "comment": "private comment",
                "feedback_type": feedback_type,
                "response_id": str(response_id),
                "user_id": OWNER_ID,
            },
        )
        assert response.status_code == 200
    answers = [event for event in events if event["event"] == "survey sent"]
    assert [a["properties"]["$survey_response_thumbs"] for a in answers] == [1, 2]
    assert {a["properties"]["$survey_submission_id"] for a in answers} == {
        response.json()["id"]
    }
    for answer in answers:
        assert answer["distinct_id"] == "feedback"
        assert answer["properties"]["$survey_id"] == "survey"
        assert answer["properties"]["$survey_completed"] is True
        assert answer["properties"]["$ai_trace_id"] == str(response_id)
    assert OWNER_ID not in repr(answers)
    assert "private comment" not in repr(answers)
    sdk.shutdown()


@pytest.mark.parametrize(
    ("survey_id", "question_id", "expected"),
    [
        ("", "", None),
        ("survey", "", None),
        ("", "thumbs", None),
        (" survey ", "thumbs", ("survey", "thumbs")),
    ],
)
def test_feedback_survey_needs_both_ids(monkeypatch, survey_id, question_id, expected):
    monkeypatch.setattr(posthog_client, "_state", posthog_client._State())
    posthog_client.init_posthog(
        Settings(
            API_KEY="test-api-key",
            MCP_API_KEY="test-mcp-key",
            POSTHOG_FEEDBACK_SURVEY_ID=survey_id,
            POSTHOG_FEEDBACK_QUESTION_ID=question_id,
        ),
    )
    assert posthog_client._state.feedback_survey == expected
