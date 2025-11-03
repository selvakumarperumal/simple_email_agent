from crewai import Agent, Task, Crew, Process, LLM
from crewai.project import CrewBase, agent, crew, task
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
from crewai.tools import BaseTool
import asyncio
from ddgs import DDGS
import time
import requests
from bs4 import BeautifulSoup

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

class SearchTool(BaseTool):
    name: str = "Search on Web"
    description: str = """
    This tool allows the agent to search the web for relevant information.
    It returns the top results including title, description, and link.

    Input: A search query.

    Output format:
    
    Title: <title>
    Link: <link>
    Description: <description>

    Title: <title>
    Link: <link>
    Description: <description>
    ...
    ...
    """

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

class ScrapeWebsiteTool(BaseTool):
    name: str = "Scrape Website"
    description: str = """
    This tool allows the agent to scrape content from a specified webpage.
    It returns the visible text content of the page.

    Input: A URL of a webpage to scrape.
    Output: The visible text content of the webpage.

    Example Input: "https://www.example.com"
    Example Output: "This is an example webpage. It contains various information about examples..."
    """

    async def _arun(self, url: str) -> str:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        return text
    
    def _run(self, url: str) -> str:
        return asyncio.run(self._arun(url))

@CrewBase
class BlogCrew():
    """Blog Writing Crew that conducts research and writes blog summaries."""

    agents_config = "./config/agents.yaml"
    tasks_config = "./config/tasks.yaml"

    @agent
    def research_agent(self) -> Agent:
        return Agent(
            config = self.agents_config["research_agent"],
            llm=LLM(
                model=f"gemini/{settings.gemini_model_name}",
                temperature=0.1,
                api_key=settings.gemini_api_key
            ),
            tools = [SearchTool(), ScrapeWebsiteTool()],
            verbose=True
        )
    
    @agent
    def writer_agent(self) -> Agent:
        return Agent(
            config = self.agents_config["writer_agent"],
            llm=LLM(
                model=f"gemini/{settings.gemini_model_name}",
                temperature=0.1,
                api_key=settings.gemini_api_key
            ),
            verbose=True
        )
    
    @task
    def research_task(self) -> Task:
        return Task(
            config = self.tasks_config["research_task"],
            agent = self.research_agent(),
        )
    
    @task
    def writing_task(self) -> Task:
        return Task(
            config = self.tasks_config["blog_task"],
            agent = self.writer_agent(),
        )
    
    @crew
    def blog_crew(self) -> Crew:
        return Crew(
            agents=[self.research_agent(), self.writer_agent()],
            tasks=[self.research_task(), self.writing_task()],
            verbose=True,
        )
    
if __name__ == "__main__":
    blog_crew = BlogCrew()
    asyncio.run(blog_crew.blog_crew().kickoff_async(inputs={"topic": "The future of electrical vehicles"}))

