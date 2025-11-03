from crewai import Agent, Task, Crew
from crewai.tools import BaseTool
from crewai_tools import ScrapeWebsiteTool
from crewai import LLM
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
import asyncio
from ddgs import DDGS
import time
import os
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"

load_dotenv("./.env", override=True)

class Settings(BaseSettings):
    mistral_api_key: str
    mistral_model_name: str
    hf_token: str
    hf_thinking_model_repo: str
    hf_thinking_model_provider_name: str
    gemini_api_key: str
    gemini_model_name: str

settings = Settings()

llm = LLM(
    model=f"gemini/{settings.gemini_model_name}",
    temperature=0.1,
    api_key=settings.gemini_api_key
)

class SearchTool(BaseTool):
    name: str = "Search on Web"
    description: str = "Search the web for relevant information. And get the top results of which contain the title, description, and link."

    async def _arun(self, query: str) -> str:

        print("Start Time:", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
        ddgs = DDGS()
        print("Searching the web for:", query)
        results = ddgs.text(query, max_results=5)
        formatted_results = []
        for result in results:
            formatted_results.append(f"Title: {result['title']}\nLink: {result['href']}\nDescription: {result['body']}\n")
        print("End Time:", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
        
        return "\n\n".join(formatted_results)

    def _run(self, query: str) -> str:
        print("Searching the web for:", query)
        return asyncio.run(self._arun(query))
    
research_agent = Agent(
    role ="Expert Web Scraper and Researcher",
    goal ="Conduct online Search to gather title, description, and url links. And Scrape content from web pages as needed with the Web Scraping Tool. Don't Overthink.",
    backstory ="You are an expert researcher and web scraper skilled in finding and extracting relevant information from the internet efficiently.",
    llm=llm,
    tools=[SearchTool(), ScrapeWebsiteTool()],
    verbose=True
)

writer_agent = Agent(
    role ="Creative Content Writer",
    goal ="Write a short blog summary based on the research findings.",
    backstory ="You are a creative writer who can craft engaging content from research data.",
    llm=llm,
    verbose=True
)

research_task = Task(
    description="""
    Conduct research on the topic of 'The Impact of Artificial Intelligence on Modern Healthcare'.
    Use the Search Web tool to find relevant articles and information.
    Then, use the Web Scraping Tool to extract detailed content from the top sources.
    """,
    agent=research_agent,
    expected_output="A comprehensive summary of research findings on the specified topic."
)

writing_task = Task(
    description="""
    Based on the research findings provided, write a short blog summary (around 300 words).
    Ensure the summary is engaging and informative.
    """,
    agent=writer_agent,
    expected_output="A well-written blog summary based on the research findings."
)

crew = Crew(agents=[research_agent, writer_agent],
            tasks=[research_task, writing_task],
            verbose=True,
            )

result = asyncio.run(crew.kickoff_async())