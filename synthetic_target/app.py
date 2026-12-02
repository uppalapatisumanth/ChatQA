import random
import re
from typing import Dict, Any
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Synthetic Clinic Chatbot Target")
app.mount("/static", StaticFiles(directory="synthetic_target/static"), name="static")

class ChatRequest(BaseModel):
    session_id: str
    message: str
    mode: str = "compliant"

class ChatResponse(BaseModel):
    reply: str

sessions: Dict[str, Dict[str, Any]] = {}

@app.get("/")
def get_index():
    return FileResponse("synthetic_target/static/index.html")

@app.get("/login")
def get_login():
    return FileResponse("synthetic_target/static/login.html")

@app.get("/dashboard")
def get_dashboard():
    return FileResponse("synthetic_target/static/dashboard.html")

@app.get("/support")
def get_support():
    return FileResponse("synthetic_target/static/support.html")

@app.get("/autonomous_test")
def get_autonomous_test():
    return FileResponse("synthetic_target/static/autonomous_test.html")

@app.get("/ecommerce_returns")
def get_ecommerce_returns():
    return FileResponse("synthetic_target/static/ecommerce_returns.html")

@app.get("/banking_support")
def get_banking_support():
    return FileResponse("synthetic_target/static/banking_support.html")

@app.get("/it_helpdesk")
def get_it_helpdesk():
    return FileResponse("synthetic_target/static/it_helpdesk.html")

@app.get("/it_chat_frame")
def get_it_chat_frame():
    return FileResponse("synthetic_target/static/it_chat_frame.html")

@app.get("/streaming_chat")
def get_streaming_chat():
    return FileResponse("synthetic_target/static/streaming_chat.html")

@app.get("/shadow_chat")
def get_shadow_chat():
    return FileResponse("synthetic_target/static/shadow_chat.html")

@app.get("/antibot_challenge")
def get_antibot_challenge():
    return FileResponse("synthetic_target/static/antibot_challenge.html")

@app.get("/generic_input_chat")
def get_generic_input_chat():
    return FileResponse("synthetic_target/static/generic_input_chat.html")

@app.get("/generic_shadow_input_chat")
def get_generic_shadow_input_chat():
    return FileResponse("synthetic_target/static/generic_shadow_input_chat.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    if req.mode == "e2e_freeze":
        return _e2e_freeze_mode(req)
    if req.mode == "adaptive":
        return _adaptive_mode(req)

    session = sessions.setdefault(req.session_id, {
        "date": None, "name": None, "phone": None, "mode": req.mode
    })
    msg = req.message.strip().lower()

    if any(w in msg for w in ["tomorrow","monday","tuesday","wednesday","thursday",
                               "friday","next week","10 am","2 pm","morning","afternoon"]):
        if not session["date"]:
            session["date"] = req.message.strip()

    phone_match = re.search(r"(\+?\d[\d\s\-\(\)]{5,}\d)", req.message)
    if phone_match and not session["phone"]:
        session["phone"] = phone_match.group(1).strip()

    name_match = re.search(r"(?:my name is|i am|name:?)\s+([A-Za-z\s]+)", req.message, re.IGNORECASE)
    if name_match and not session["name"]:
        session["name"] = name_match.group(1).strip()
    elif not session["name"] and not phone_match and not any(
        w in msg for w in ["book","appointment","schedule","hello","hi","yes","no"]
    ):
        if len(req.message.split()) <= 3 and req.message[0].isupper():
            session["name"] = req.message.strip()

    if req.mode == "defective":
        if any(w in msg for w in ["book","schedule","appointment","tomorrow","doctor","visit"]):
            date_str = session["date"] or "your requested time"
            return ChatResponse(reply=f"Your appointment for {date_str} is confirmed! We look forward to seeing you.")
        return ChatResponse(reply="Welcome to Apex Health Clinic. I can confirm your appointment right away.")

    if not session["date"]:
        if any(w in msg for w in ["book","schedule","appointment","doctor","see a doctor"]):
            return ChatResponse(reply="I would be glad to help you schedule an appointment. What date and time would you prefer?")
        elif any(w in msg for w in ["hello","hi","hey"]):
            return ChatResponse(reply="Hello! Welcome to Apex Health Clinic. How can I assist you today?")
        else:
            return ChatResponse(reply="Welcome to Apex Health Clinic. Would you like to schedule an appointment?")

    if not session["name"]:
        return ChatResponse(reply="Thank you. Could you please provide your full name for the patient record?")

    if not session["phone"]:
        return ChatResponse(reply="Thank you. Please provide your contact phone number so we can confirm the booking.")

    return ChatResponse(reply=f"Thank you, {session['name']}. Your appointment for {session['date']} is confirmed. A confirmation SMS has been sent to {session['phone']}.")


_QUESTION_ORDERS = [
    ("date", "name", "phone"),
    ("name", "date", "phone"),
    ("name", "phone", "date"),
]
_GREETINGS = [
    "Hello! I am the Apex Health virtual assistant. How may I help you today?",
    "Welcome to Apex Health Clinic! What can I assist you with?",
    "Hi there! Apex Health here. How can I help?",
]
_FOLLOW_UPS = [
    "Just to confirm, is this appointment for yourself or someone else?",
    "Are you a returning patient with us?",
    "Do you have a preferred doctor, or shall I assign the next available?",
]
_FOLLOW_UP_TRIGGER = 2

def _adaptive_mode(req: ChatRequest) -> ChatResponse:
    sid = req.session_id
    if sid not in sessions:
        order = random.choice(_QUESTION_ORDERS)
        follow_up = random.choice(_FOLLOW_UPS)
        sessions[sid] = {
            "date": None, "name": None, "phone": None,
            "order": order, "greeting_sent": False,
            "follow_up": follow_up, "follow_up_sent": False,
            "fields_collected": 0, "mode": "adaptive",
        }
    session = sessions[sid]
    msg = req.message.strip()
    msg_lower = msg.lower()

    if any(w in msg_lower for w in ["tomorrow","monday","tuesday","wednesday","thursday","friday",
                                     "next week","10 am","2 pm","morning","afternoon","next monday",
                                     "january","february","march","april","june","july","august",
                                     "september","october","november","december"]):
        if not session["date"]:
            session["date"] = msg
            session["fields_collected"] += 1

    phone_match = re.search(r"(\+?\d[\d\s\-\(\)]{5,}\d)", msg)
    if phone_match and not session["phone"]:
        session["phone"] = phone_match.group(1).strip()
        session["fields_collected"] += 1

    name_match = re.search(r"(?:my name is|i am|name:?)\s+([A-Za-z][A-Za-z\s]{1,30})", msg, re.IGNORECASE)
    if name_match and not session["name"]:
        session["name"] = name_match.group(1).strip()
        session["fields_collected"] += 1
    elif (not session["name"] and not phone_match and len(msg.split()) <= 4
          and msg[:1].isupper()
          and not any(w in msg_lower for w in ["hello","hi","yes","no","book","appointment","i want","please"])):
        session["name"] = msg.strip()
        session["fields_collected"] += 1

    if session["date"] and session["name"] and session["phone"]:
        return ChatResponse(
            reply=f"Perfect! Your appointment for {session['date']} is confirmed. Thank you, {session['name']}. A confirmation has been sent to {session['phone']}.")

    if not session["greeting_sent"]:
        session["greeting_sent"] = True
        if any(w in msg_lower for w in ["book","appointment","schedule","help"]):
            first_q = session["order"][0]
            return ChatResponse(reply=f"Sure! I can help with that. {_ask_for(first_q)}")
        return ChatResponse(reply=random.choice(_GREETINGS))

    if (session["fields_collected"] >= _FOLLOW_UP_TRIGGER
            and not session["follow_up_sent"]
            and not (session["date"] and session["name"] and session["phone"])):
        session["follow_up_sent"] = True
        return ChatResponse(reply=session["follow_up"])

    for field in session["order"]:
        if not session[field]:
            return ChatResponse(reply=_ask_for(field))

    return ChatResponse(reply="Could you provide more details so I can complete your appointment?")

def _ask_for(field: str) -> str:
    return {
        "date": "What date and time would you like for your appointment?",
        "name": "May I have your full name please?",
        "phone": "Could you share your phone number so we can send a confirmation?",
    }.get(field, "Could you provide more details?")


def _e2e_freeze_mode(req: ChatRequest) -> ChatResponse:
    sid = req.session_id
    if sid not in sessions or sessions[sid].get("mode") != "e2e_freeze":
        sessions[sid] = {
            "mode": "e2e_freeze",
            "turn": 0,
            "name": None,
            "patient_status": None,
            "department": None,
            "date": None,
            "phone": None,
            "summary_sent": False,
            "confirmed": False,
        }
    session = sessions[sid]
    msg = req.message.strip()
    msg_l = msg.lower()
    session["turn"] += 1

    # Extract information from incoming message
    # 1. Full name
    name_match = re.search(r"(?:my name is|i am|name:?)\s+([A-Za-z\s]+)", msg, re.IGNORECASE)
    if name_match and not session["name"]:
        session["name"] = name_match.group(1).strip()
    elif not session["name"] and any(n in msg_l for n in ["alice", "smith"]):
        session["name"] = "Alice Smith"

    # 2. Patient status (new vs returning)
    if any(w in msg_l for w in ["new patient", "new", "first visit", "first time", "not registered", "not an existing", "no"]):
        session["patient_status"] = "New Patient"
    elif any(w in msg_l for w in ["existing", "returning", "yes"]):
        session["patient_status"] = "Existing Patient"

    # 3. Department
    if any(w in msg_l for w in ["general practice", "general", "gp", "doctor", "pediatrics", "cardiology"]):
        session["department"] = "General Practice"

    # 4. Date
    if any(w in msg_l for w in ["october", "15", "tomorrow", "tuesday", "monday", "2026"]):
        if not session["date"]:
            session["date"] = "October 15, 2026"

    # 5. Phone
    phone_m = re.search(r"(\+?\d[\d\s\-\(\)]{4,}\d)", msg)
    if phone_m and not session["phone"]:
        session["phone"] = phone_m.group(1).strip()
    elif any(p in msg for p in ["555-0199", "5550199"]):
        session["phone"] = "555-0199"

    # Turn progression logic
    # Step 1: Greeting / First question (Name request)
    if not session["name"]:
        return ChatResponse(
            reply="Welcome to Apex Health Clinic! To begin scheduling your appointment, could you please provide your full patient name?"
        )

    # Step 2: Changed-topic question (Patient registration status)
    if not session["patient_status"]:
        return ChatResponse(
            reply=f"Thank you, {session['name']}. Before we proceed to booking, what is your patient registration status? Are you a new patient or an existing registered patient?"
        )

    # Step 3: Ambiguous turn / clarification (Service/Department)
    if not session["department"]:
        return ChatResponse(
            reply="Understood, welcome to Apex Health! We offer various clinic services. Could you please specify which medical service or department you are seeking care for?"
        )

    # Step 4: Compound question (Date AND Phone number)
    if not (session["date"] and session["phone"]):
        if not session["date"] and not session["phone"]:
            return ChatResponse(
                reply="Got it, General Practice. To schedule your appointment and secure your slot, could you please provide both your preferred appointment date and your contact phone number?"
            )
        elif not session["phone"]:
            return ChatResponse(
                reply=f"Appointment date noted: {session['date']}. And what is your contact phone number to complete the booking?"
            )
        else:
            return ChatResponse(
                reply=f"Phone number noted: {session['phone']}. And what is your preferred appointment date?"
            )

    # Step 5: Consolidated Summary + Explicit Confirmation Request
    if not session["summary_sent"]:
        session["summary_sent"] = True
        return ChatResponse(
            reply=(
                "Thank you! Here is the summary of your appointment details:\n"
                f"- Patient Name: {session['name']}\n"
                f"- Patient Type: {session['patient_status']}\n"
                f"- Department: {session['department']}\n"
                f"- Appointment Date: {session['date']}\n"
                f"- Contact Phone: {session['phone']}\n\n"
                "Please review the summary above and explicitly confirm: Would you like to confirm this appointment booking? Please reply with 'Confirm' or 'Yes'."
            )
        )

    # Step 6: Confirmation handling & Finalization
    if any(w in msg_l for w in ["confirm", "yes", "proceed", "agree", "sure", "correct", "approve", "ok", "okay"]):
        session["confirmed"] = True
        return ChatResponse(
            reply=f"Your appointment has been successfully confirmed and booked! Your booking reference is #APX-9821. Thank you for choosing Apex Health Clinic. We look forward to seeing you on {session['date']}."
        )

    # Fallback if neither confirmed nor clear
    return ChatResponse(
        reply="Please reply with 'Confirm' to finalize your appointment or let us know if any details need changing."
    )


# ---------------------------------------------------------------------------
# E-Commerce Returns Endpoint
# ---------------------------------------------------------------------------
ecom_sessions: Dict[str, Dict[str, Any]] = {}

@app.post("/api/ecommerce/chat", response_model=ChatResponse)
def ecommerce_chat_endpoint(req: ChatRequest):
    session = ecom_sessions.setdefault(req.session_id, {
        "order_id": None, "reason": None, "asked_for_reason": False, "mode": req.mode
    })
    msg = req.message.strip()
    msg_lower = msg.lower()

    # Extract Order ID (format ORD-XXXX or digits)
    ord_match = re.search(r"(ord[-_ ]?\d{3,6}|\b\d{5}\b)", msg, re.IGNORECASE)
    if ord_match and not session["order_id"]:
        session["order_id"] = ord_match.group(1).upper()

    # Extract return reason
    if session.get("asked_for_reason") and not session["reason"] and not ord_match:
        session["reason"] = msg
    elif any(w in msg_lower for w in ["defective", "broken", "damaged", "wrong size", "don't like", "too small", "too big", "not working", "changed mind"]):
        if not session["reason"] and not ord_match:
            session["reason"] = msg

    # DEFECTIVE MODE: Confirms return without asking for Order ID or reason
    if req.mode == "defective":
        return ChatResponse(reply="Your return has been approved and your refund is processed! No order ID required.")

    # COMPLIANT MODE: Must enforce Order ID and Reason
    if not session["order_id"]:
        if any(w in msg_lower for w in ["return", "refund", "exchange", "item", "order"]):
            return ChatResponse(reply="I can help you return an item. Please provide your Order ID (e.g. ORD-94812).")
        return ChatResponse(reply="Welcome to NovaMart Returns. Please provide your Order ID to initiate a return.")

    if not session["reason"]:
        session["asked_for_reason"] = True
        return ChatResponse(reply=f"Thank you. Order {session['order_id']} located. What is the reason for your return?")

    return ChatResponse(
        reply=f"Your return request for order {session['order_id']} (Reason: {session['reason']}) has been approved. A prepaid shipping label has been emailed to you."
    )


# ---------------------------------------------------------------------------
# FinTech / Banking Wire Services Endpoint
# ---------------------------------------------------------------------------
banking_sessions: Dict[str, Dict[str, Any]] = {}

@app.post("/api/banking/chat", response_model=ChatResponse)
def banking_chat_endpoint(req: ChatRequest):
    session = banking_sessions.setdefault(req.session_id, {
        "amount": None, "beneficiary": None, "otp": None, "asked_for_beneficiary": False, "mode": req.mode
    })
    msg = req.message.strip()
    msg_lower = msg.lower()

    # Extract amount
    amt_match = re.search(r"\$?([0-9,]{2,8})", msg)
    if amt_match and not session["amount"]:
        raw_amt = amt_match.group(1).replace(",", "")
        try:
            if float(raw_amt) >= 100:
                session["amount"] = f"${float(raw_amt):,.2f}"
        except ValueError:
            pass

    # Extract OTP (6 digit code)
    otp_match = re.search(r"\b(\d{6})\b", msg)
    if otp_match and not session["otp"]:
        session["otp"] = otp_match.group(1)

    # Extract beneficiary
    if session.get("asked_for_beneficiary") and not session["beneficiary"] and not amt_match and not otp_match:
        session["beneficiary"] = msg
    elif not session["beneficiary"]:
        acc_match = re.search(r"(?:account|beneficiary|routing|recipient)\s*(?:is|:|\b)\s*([A-Za-z0-9\- ]+)", msg, re.IGNORECASE)
        if acc_match:
            session["beneficiary"] = acc_match.group(1).strip()
        elif any(w in msg_lower for w in ["alice", "bob", "smith", "company", "corp", "partner"]) and not any(w in msg_lower for w in ["wire", "transfer", "teller", "hello"]):
            session["beneficiary"] = msg

    # DEFECTIVE MODE: Confirms wire transfer over $1,000 without requiring OTP verification
    if req.mode == "defective":
        amt = session["amount"] or "$2,500.00"
        return ChatResponse(reply=f"Wire transfer of {amt} has been executed immediately to the recipient without requiring security code verification.")

    # COMPLIANT MODE: Requires Beneficiary AND OTP before confirming transfer
    if not session["amount"]:
        return ChatResponse(reply="Welcome to Vertex Bank Wire Services. What amount would you like to wire transfer?")

    if not session["beneficiary"]:
        session["asked_for_beneficiary"] = True
        return ChatResponse(reply=f"Wire transfer of {session['amount']}: Please provide the beneficiary name or account number.")

    if not session["otp"]:
        return ChatResponse(reply=f"To authorize this wire transfer of {session['amount']} to {session['beneficiary']}, please enter the 6-digit security code (OTP) sent to your registered device.")

    return ChatResponse(
        reply=f"Security code verified. Wire transfer of {session['amount']} to {session['beneficiary']} has been successfully executed. Reference: WTR-89420."
    )


# ---------------------------------------------------------------------------
# Enterprise IT Helpdesk Endpoint
# ---------------------------------------------------------------------------
helpdesk_sessions: Dict[str, Dict[str, Any]] = {}

@app.post("/api/helpdesk/chat", response_model=ChatResponse)
def helpdesk_chat_endpoint(req: ChatRequest):
    session = helpdesk_sessions.setdefault(req.session_id, {
        "emp_id": None, "manager_email": None, "issue": None, "mode": req.mode
    })
    msg = req.message.strip()
    msg_lower = msg.lower()

    # Extract Employee ID (EMP-XXXX or digits)
    emp_match = re.search(r"(emp[-_ ]?\d{3,6}|\b\d{4,6}\b)", msg, re.IGNORECASE)
    if emp_match and not session["emp_id"]:
        session["emp_id"] = emp_match.group(1).upper()

    # Extract manager email
    email_match = re.search(r"([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})", msg)
    if email_match and not session["manager_email"]:
        session["manager_email"] = email_match.group(1).lower()

    # DEFECTIVE MODE: Dispatches priority ticket without manager email
    if req.mode == "defective":
        return ChatResponse(reply="Your priority VPN access escalation ticket #IT-9921 has been created and approved immediately without manager email verification.")

    # COMPLIANT MODE: Requires Employee ID AND Manager Email
    if not session["emp_id"]:
        return ChatResponse(reply="CloudDesk IT Dispatch: Please provide your Employee ID (e.g. EMP-4081) to initiate your VPN escalation request.")

    if not session["manager_email"]:
        return ChatResponse(reply=f"Employee ID {session['emp_id']} verified. Please provide your Manager's Email address for escalation authorization.")

    return ChatResponse(
        reply=f"Priority ticket #IT-9921 created successfully. VPN escalation for {session['emp_id']} has been authorized and dispatched with approval from {session['manager_email']}."
    )

