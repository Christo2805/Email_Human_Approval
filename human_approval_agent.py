
import os
import re
import base64

from dotenv import load_dotenv
from email.message import EmailMessage

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from crewai import Agent, Task, Crew, Process
from crewai.tools import tool


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMAIL_USER = os.getenv("EMAIL_USER")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing in .env")

if not EMAIL_USER:
    raise ValueError("EMAIL_USER is missing in .env")


# ==========================================
# 2. GMAIL CONFIGURATION
# ==========================================

SCOPES = [
    "https://www.googleapis.com/auth/gmail.send"
]

approved_email = None
human_approved = False


# ==========================================
# 3. GMAIL OAUTH AUTHENTICATION
# ==========================================

def get_gmail_service():

    creds = None

    # Load existing token
    if os.path.exists("token.json"):

        creds = Credentials.from_authorized_user_file(
            "token.json",
            SCOPES
        )

    # Refresh or request authorization
    if not creds or not creds.valid:

        if creds and creds.expired and creds.refresh_token:

            creds.refresh(Request())

        else:

            flow = InstalledAppFlow.from_client_secrets_file(
                "credentials.json",
                SCOPES
            )

            creds = flow.run_local_server(port=0)

        # Save new token
        with open("token.json", "w") as token:

            token.write(creds.to_json())

    # Connect to Gmail API
    service = build(
        "gmail",
        "v1",
        credentials=creds
    )

    return service


# ==========================================
# 4. GMAIL EMAIL SENDING FUNCTION
# ==========================================

def send_gmail(to, subject, body):

    service = get_gmail_service()

    message = EmailMessage()

    message["To"] = to
    message["From"] = EMAIL_USER
    message["Subject"] = subject

    message.set_content(body)

    # Encode email
    encoded_message = base64.urlsafe_b64encode(
        message.as_bytes()
    ).decode()

    # Send email
    result = service.users().messages().send(

        userId="me",

        body={
            "raw": encoded_message
        }

    ).execute()

    return result["id"]


# ==========================================
# 5. EMAIL SENDING TOOL
# ==========================================

@tool("Send Approved Thank You Email")
def send_approved_email() -> str:
    """
    Send the approved thank-you email using Gmail API.
    Human approval is mandatory.
    """

    global approved_email, human_approved

    if not human_approved:

        raise ValueError(
            "Human approval is required."
        )

    if not approved_email:

        raise ValueError(
            "No approved email available."
        )

    message_id = send_gmail(

        to=approved_email["to"],

        subject=approved_email["subject"],

        body=approved_email["body"]

    )

    return (
        "SUCCESS: Email sent to "
        + approved_email["to"]
        + ". Gmail Message ID: "
        + message_id
    )


# ==========================================
# 6. EMAIL WRITER AGENT
# ==========================================

email_writer = Agent(

    role="Professional Email Writer",

    goal=(
        "Create a professional and personalized "
        "thank-you email for clients."
    ),

    backstory=(
        "You are an experienced business communication "
        "specialist. You write professional, friendly "
        "and concise thank-you emails."
    ),

    llm=OPENAI_MODEL,

    verbose=True
)


# ==========================================
# 7. EMAIL WRITING TASK
# ==========================================

write_email_task = Task(

    description="""
    Create a professional thank-you email.

    Client Name: {client_name}

    Client Email: {client_email}

    Interaction Details: {interaction_details}

    Instructions:

    1. Thank the client for their time.
    2. Mention the interaction details.
    3. Use a professional and friendly tone.
    4. Keep the email concise.
    5. Do not invent information.

    Return exactly this format:

    Subject: Your email subject

    Body:
    Dear Client Name,

    Your email content.

    Best regards,
    Customer Support Team
    """,

    expected_output=(
        "A professional email with Subject and Body."
    ),

    agent=email_writer
)


# ==========================================
# 8. EMAIL SENDER AGENT
# ==========================================

email_sender = Agent(

    role="Approved Email Sending Specialist",

    goal=(
        "Send only the email explicitly approved "
        "by the human."
    ),

    backstory=(
        "You are an email sending specialist. "
        "You must use the Gmail sending tool to send "
        "the exact approved email. Never send without "
        "human authorization."
    ),

    tools=[send_approved_email],

    llm=OPENAI_MODEL,

    verbose=True
)


# ==========================================
# 9. EMAIL SENDING TASK
# ==========================================

send_email_task = Task(

    description="""
    The human has explicitly approved the email.

    Call the Send Approved Thank You Email tool
    exactly once.

    Do not change the recipient, subject or body.

    Report the actual result returned by the tool.
    """,

    expected_output=(
        "Confirmation from the Gmail sending tool."
    ),

    agent=email_sender
)


# ==========================================
# 10. PARSE GENERATED EMAIL
# ==========================================

def parse_email(email_text):

    subject_match = re.search(
        r"(?im)^Subject:\s*(.+)$",
        email_text
    )

    body_match = re.search(
        r"(?im)^Body:\s*",
        email_text
    )

    if not subject_match or not body_match:

        raise ValueError(
            "Unable to extract email subject and body."
        )

    subject = subject_match.group(1).strip()

    body = email_text[body_match.end():].strip()

    if not subject or not body:

        raise ValueError("Generated email is incomplete.")

    return subject, body


# ==========================================
# 11. MAIN EXECUTION
# ==========================================

def main():

    global approved_email, human_approved

    print("\n====================================")
    print("    HUMAN APPROVAL EMAIL AGENT")
    print("====================================")

    # Get client information

    client_name = input(
        "\nEnter Client Name: "
    ).strip()

    client_email = input(
        "Enter Client Email: "
    ).strip()

    interaction_details = input(
        "Enter Interaction Details: "
    ).strip()

    if not client_name or not interaction_details:

        print("Client information is incomplete.")
        return

    if not re.fullmatch(
        r"[^@\s]+@[^@\s]+\.[^@\s]+",
        client_email
    ):

        print("Invalid client email address.")
        return

    # ======================================
    # STEP 1: EMAIL GENERATION
    # ======================================

    print("\nGenerating email using CrewAI...\n")

    writer_crew = Crew(

        agents=[email_writer],

        tasks=[write_email_task],

        process=Process.sequential,

        verbose=True
    )

    result = writer_crew.kickoff(

        inputs={

            "client_name": client_name,

            "client_email": client_email,

            "interaction_details": interaction_details

        }
    )

    subject, body = parse_email(result.raw)

    # Store the generated email

    approved_email = {

        "to": client_email,

        "subject": subject,

        "body": body

    }

    # ======================================
    # STEP 2: DISPLAY GENERATED EMAIL
    # ======================================

    print("\n====================================")
    print("          GENERATED EMAIL")
    print("====================================")

    print("\nTo:", client_email)

    print("\nSubject:", subject)

    print("\nBody:\n")

    print(body)

    print("\n====================================")
    print("          HUMAN APPROVAL")
    print("====================================")

    # ======================================
    # STEP 3: HUMAN APPROVAL
    # ======================================

    approval = input(
        "\nApprove this email? (yes/no): "
    ).strip().lower()

    if approval not in ["yes", "y"]:

        print("\nEmail rejected.")
        print("No email has been sent.")

        approved_email = None
        human_approved = False

        return

    human_approved = True

    print("\nHuman approval received!")

    # ======================================
    # STEP 4: EMAIL SENDING
    # ======================================

    print("\nStarting Email Sending Agent...\n")

    try:

        # Run the Gmail sender agent
        sender_crew = Crew(

            agents=[email_sender],

            tasks=[send_email_task],

            process=Process.sequential,

            verbose=True
        )

        result = sender_crew.kickoff()

        output = str(result.raw)

        # Verify that the tool returned success
        if (
            "SUCCESS: Email sent to" in output
            and "Gmail Message ID:" in output
        ):

            print("\n====================================")
            print("          EMAIL SENT SUCCESSFULLY")
            print("====================================")

            print(output)

        else:

            print("\nEmail sending was not confirmed.")
            print("Please check the tool output below:")
            print(output)

    except Exception as e:

        print("\nEmail sending failed!")
        print("Error:", str(e))

    finally:

        # Reset approval
        human_approved = False
        approved_email = None


# ==========================================
# 12. START APPLICATION
# ==========================================

if __name__ == "__main__":

    main()
