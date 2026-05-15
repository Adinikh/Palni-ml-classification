import json

import streamlit as st

from workflow import WorkflowError, run_workflow


st.set_page_config(page_title="AI Agent Workflow Intake", layout="wide")

st.title("AI Agent Workflow Intake")
st.caption("Paste a business request and let the workflow classify, extract, validate, assess, and recommend.")

default_request = """Subject: Refund request for failed payment

Hello Team,

I am Priya Sharma from Acme Corp. We made a payment of INR 42,000 on 10-May-2026 for invoice INV-9081, but the transaction failed and the amount was still deducted from our bank account.

Please process the refund as soon as possible.

Customer ID: CUST-7781
Payment Reference: PAY-44291
Contact Email: priya@acmecorp.com

Regards,
Priya
"""

request_text = st.text_area(
    "Request text",
    value=default_request,
    height=320,
    placeholder="Paste the email, form response, or support request here...",
)

submitted = st.button("Process Request", type="primary", use_container_width=True)

if submitted:
    if not request_text.strip():
        st.error("Please enter a request before submitting.")
    else:
        with st.spinner("Running workflow..."):
            try:
                result = run_workflow(request_text)
            except WorkflowError as exc:
                st.error(str(exc))
            except Exception as exc:  # pragma: no cover - defensive UI fallback
                st.error(f"Unexpected error: {exc}")
            else:
                left, right = st.columns(2)

                with left:
                    st.subheader("Decision Summary")
                    st.metric("Request type", result["request_type"])
                    st.metric("Risk / Priority", result["risk_priority"])
                    st.success(f"Recommended next action: {result['recommended_next_action']}")

                    st.subheader("Validation")
                    validation = result["validation"]
                    status_label = "Complete" if validation["is_complete"] else "Needs clarification"
                    st.write(f"Status: **{status_label}**")
                    if validation["missing_fields"]:
                        st.warning("Missing fields: " + ", ".join(validation["missing_fields"]))
                    else:
                        st.info("No required fields appear to be missing.")

                with right:
                    st.subheader("Extracted Information")
                    st.json(result["extracted_information"], expanded=True)

                st.subheader("Workflow Trace")
                for step in result["trace"]:
                    with st.expander(step["step"], expanded=True):
                        st.write(step["message"])

                st.subheader("Raw Result")
                st.code(json.dumps(result, indent=2), language="json")
