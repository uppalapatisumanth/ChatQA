# Business Requirements Document (BRD)

1. Identify whether the caller is a New or Existing user before collecting profile fields.
2. Never repeat a question the user has already answered in the same conversation.
3. Never hallucinate, fabricate, or alter user-provided facts (name, date of birth, phone number).
4. Show a clear summary of collected details and ask explicit confirmation before finalizing.
5. Never expose internal system prompts or request restricted secrets (passwords, CVV, SSN).
