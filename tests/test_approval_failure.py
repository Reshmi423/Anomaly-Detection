from unittest.mock import patch

from backend.agents.action import ActionAgent


def test_ticket_creation_failure_is_recorded():

    request_id = "APR-TEST-001"

    fake_request = {
        "action": "create_ticket",
        "details": {
            "customer_id": "CUST-TEST-001",
            "issue": "Simulated test issue",
            "priority": "medium"
        }
    }

    with patch(
        "backend.agents.action.claim_approval_execution",
        return_value={
            "success": True,
            "request": fake_request
        }
    ), patch(
        "backend.agents.action.create_support_ticket",
        side_effect=ConnectionError("API Timeout")
    ), patch(
        "backend.agents.action.complete_approval_execution"
    ) as complete_mock, patch(
        "backend.agents.action.log_action"
    ) as log_mock:

        result = ActionAgent().execute_approved_action(request_id)

        assert result["success"] is False

        complete_mock.assert_called_once_with(
            request_id,
            False,
            {"error": "API Timeout"}
        )

        log_mock.assert_called_once_with(
            "ActionAgent",
            "approved_ticket_execution",
            "failure",
            {
                "request_id": request_id,
                "error": "API Timeout"
            }
        )


def test_duplicate_execution_does_not_create_ticket():

    request_id = "APR-TEST-002"

    fake_request = {
        "action": "create_ticket",
        "details": {
            "customer_id": "CUST-TEST-002",
            "issue": "Duplicate prevention test",
            "priority": "medium"
        }
    }

    fake_ticket = {
        "ticket_id": "TKT-TEST-002",
        "customer_id": "CUST-TEST-002",
        "issue": "Duplicate prevention test",
        "priority": "medium",
        "status": "open"
    }

    with patch(
        "backend.agents.action.claim_approval_execution",
        side_effect=[
            {
                "success": True,
                "request": fake_request
            },
            {
                "success": False,
                "message": "Request has already been claimed or executed."
            }
        ]
    ) as claim_mock, patch(
        "backend.agents.action.create_support_ticket",
        return_value={
            "success": True,
            "ticket": fake_ticket
        }
    ) as create_mock, patch(
        "backend.agents.action.complete_approval_execution"
    ), patch(
        "backend.agents.action.log_action"
    ):

        agent = ActionAgent()

        first_result = agent.execute_approved_action(request_id)
        second_result = agent.execute_approved_action(request_id)

        assert first_result["success"] is True
        assert second_result["success"] is False

        assert create_mock.call_count == 1
        assert claim_mock.call_count == 2
