from crewai import Agent, Task, Crew
from crewai.tools import BaseTool
from crewai import LLM
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
import asyncio

load_dotenv("./.env", override=True)

class Settings(BaseSettings):
    mistral_api_key: str
    mistral_model_name: str

settings = Settings()

llm = LLM(
    model=f"mistral/{settings.mistral_model_name}",
    temperature=0.1,
    api_key=settings.mistral_api_key
)

class ReplaceJaronsTool(BaseTool):
    name: str = "Jargon Replacer"
    description: str = "Suggests simpler alternatives for jargon in emails."

    async def _arun(self, email: str) -> str:
        # Simple implementation for demonstration purposes
        jargon_dict = {
            "leverage": "use",
            "synergy": "collaboration",
            "paradigm": "model",
            "bandwidth": "capacity"
        }
        suggestions = []
        email_lower = email.lower()
        for jargon, simple_term in jargon_dict.items():
            if jargon in email_lower:
                suggestions.append(f"Consider replacing '{jargon}' with '{simple_term}'.")
        return "\n".join(suggestions)

    def _run(self, email: str) -> str:
        return asyncio.run(self._arun(email))
    
email_assistant = Agent(
    role ="Email Assistant",
    goal ="Improve emails and make them sounds more professional",
    backstory ="You are an expert email writer with years of experience in crafting professional and effective emails.",
    llm=llm,
    tools=[ReplaceJaronsTool()],
    verbose=True
)

original_email = """
Hi John,
I hope this email finds you well. I wanted to follow up on our previous conversation regarding the project timeline. Please let me know if you have any updates.
Best regards,
Jane
"""

email_task = Task(
    description=f"""
    Improve the professionalism of the following email.
    Original Email:
    {original_email}
    """,
    agent=email_assistant,
    expected_output="A professionally rewritten version of the original email."
)

crew = Crew(agents=[email_assistant],
            tasks=[email_task],
            verbose=True,
            )

result = asyncio.run(crew.kickoff_async())