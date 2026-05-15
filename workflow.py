from __future__ import annotations

from typing import Any

from llm_client import LLMClient, LLMClientError


class WorkflowError(Exception):
    pass


REQUEST_REQUIREMENTS = {
    "refund_request": ["customer_name", "company", "amount", "invoice_number", "payment_reference", "contact_email"],
    "contract_review": ["requester_name", "company", "document_name", "deadline", "contact_email"],
    "support_issue": ["customer_name", "company", "issue_summary", "impact", "contact_email"],
    "invoice_query": ["customer_name", "company", "invoice_number", "issue_summary", "contact_email"],
    "general_request": ["requester_name", "issue_summary", "contact_email"],
}


def classify_request(request_text: str, client: LLMClient) -> dict[str, Any]:
    system_prompt = """
You classify incoming business requests.
Return JSON with keys:
- request_type: one of refund_request, contract_review, support_issue, invoice_query, general_request
- rationale: short explanation
""".strip()
    user_prompt = f"Classify this request:\n\n{request_text}"
    return client.ask_json(system_prompt, user_prompt)


def extract_information(request_text: str, request_type: str, client: LLMClient) -> dict[str, Any]:
    system_prompt = f"""
You extract structured details from a business request.
The request type is {request_type}.
Return JSON with these keys:
- requester_name
- customer_name
- company
- contact_email
- amount
- currency
- invoice_number
- payment_reference
- customer_id
- transaction_date
- deadline
- document_name
- issue_summary
- impact
- requested_action
- notes
Use null if unknown.
""".strip()
    user_prompt = f"Extract structured information from this request:\n\n{request_text}"
    return client.ask_json(system_prompt, user_prompt)


def validate_completeness(request_type: str, extracted: dict[str, Any]) -> dict[str, Any]:
    required_fields = REQUEST_REQUIREMENTS.get(request_type, REQUEST_REQUIREMENTS["general_request"])
    missing_fields = [field for field in required_fields if not extracted.get(field)]
    return {
        "is_complete": not missing_fields,
        "missing_fields": missing_fields,
    }


def assess_risk_or_priority(request_type: str, extracted: dict[str, Any], validation: dict[str, Any]) -> str:
    if not validation["is_complete"]:
        return "medium"

    issue_summary = (extracted.get("issue_summary") or "").lower()
    requested_action = (extracted.get("requested_action") or "").lower()

    if request_type == "refund_request":
        return "high"
    if "urgent" in issue_summary or "urgent" in requested_action:
        return "high"
    if request_type in {"support_issue", "contract_review"}:
        return "medium"
    return "low"


def recommend_next_action(request_type: str, validation: dict[str, Any], risk_priority: str) -> str:
    if not validation["is_complete"]:
        missing = ", ".join(validation["missing_fields"])
        return f"Request clarification from the requester for: {missing}."
    if request_type == "refund_request":
        return "Route to finance operations for transaction verification and refund processing."
    if request_type == "contract_review":
        return "Route to legal review and confirm the expected turnaround time."
    if request_type == "support_issue":
        return "Create a support ticket, set the priority, and assign it to the support queue."
    if request_type == "invoice_query":
        return "Send to accounts receivable for invoice verification and customer follow-up."
    if risk_priority == "high":
        return "Escalate to the operations lead for immediate triage."
    return "Route to the general operations queue for standard handling."


def run_workflow(request_text: str) -> dict[str, Any]:
    try:
        client = LLMClient()
        classification = classify_request(request_text, client)
        request_type = classification["request_type"]
        extracted = extract_information(request_text, request_type, client)
    except LLMClientError as exc:
        raise WorkflowError(str(exc)) from exc
    except KeyError as exc:
        raise WorkflowError(f"Workflow output missing expected field: {exc}") from exc

    validation = validate_completeness(request_type, extracted)
    risk_priority = assess_risk_or_priority(request_type, extracted, validation)
    next_action = recommend_next_action(request_type, validation, risk_priority)

    return {
        "request_type": request_type,
        "classification_rationale": classification.get("rationale", ""),
        "extracted_information": extracted,
        "validation": validation,
        "risk_priority": risk_priority,
        "recommended_next_action": next_action,
        "trace": [
            {"step": "1. Classification", "message": classification.get("rationale", "Classification completed.")},
            {"step": "2. Extraction", "message": "Structured fields were extracted from the request."},
            {
                "step": "3. Validation",
                "message": "All required fields are present."
                if validation["is_complete"]
                else f"Missing fields detected: {', '.join(validation['missing_fields'])}.",
            },
            {"step": "4. Risk / Priority", "message": f"Assigned priority: {risk_priority}."},
            {"step": "5. Recommendation", "message": next_action},
        ],
    }
