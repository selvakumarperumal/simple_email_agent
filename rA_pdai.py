from pydantic_ai.models.google import GoogleModel
from pydantic_ai import Agent, RunContext
from pydantic_ai.providers.google import GoogleProvider
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
import asyncio
from pydantic import BaseModel
from ddgs import DDGS
import time
import requests
from bs4 import BeautifulSoup

load_dotenv("./.env", override=True)

class Settings(BaseSettings):
    gemini_api_key: str
    gemini_model_name: str

settings = Settings()

google_provider = GoogleProvider(api_key=settings.gemini_api_key)
google_model = GoogleModel(
    model_name=settings.gemini_model_name,
    provider=google_provider,
)

# Create the research agent
agent = Agent(
    model=google_model,
    system_prompt=(
        """
        You are a helpful research assistant that can perform web searches, scrape website content, and summarize information.
        Use the provided tools to gather and process information as needed to answer user queries effectively.
        About Search Tool: Use this tool to search the web for relevant information. It returns the top results including title, description, and link.
        About Scrape Website Tool: Use this tool to scrape content from a specified webpage. It returns the visible text content of the page.
        About Summarize Tool: Use this tool to create a concise summary of the information gathered from searches and scrapes.
        
        Remember to use the tools appropriately.
        After getting search results, you can use the Scrape Website Tool to get more detailed content from specific links if needed.
        scrape all the links that you find relevant.
        Finally, use the Summarize Tool to compile the information into a coherent response."""
    )
)

# Tool 1: Search the web
@agent.tool
async def search_web(ctx: RunContext[None], query: str) -> str:
    """
    Search the web for relevant information using DuckDuckGo.
    Returns the top results including title, description, and link.
    
    Args:
        query: The search query to look up
        
    Returns:
        Formatted search results with titles, links, and descriptions
    """
    print(f"\n🔍 Tool Called: search_web(query='{query}')")
    print(f"  ⏰ Start Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}")
    
    try:
        ddgs = DDGS()
        results = ddgs.text(query, max_results=5)
        
        formatted_results = []
        for i, result in enumerate(results, 1):
            formatted_results.append(
                f"Result {i}:\n"
                f"Title: {result['title']}\n"
                f"Link: {result['href']}\n"
                f"Description: {result['body']}\n"
            )
        
        output = "\n".join(formatted_results)
        print(f"  ⏰ End Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}")
        print(f"  ✅ Found {len(results)} results")
        
        return output
    
    except Exception as e:
        error_msg = f"Error searching the web: {str(e)}"
        print(f"  ❌ {error_msg}")
        return error_msg


# Tool 2: Scrape website content
@agent.tool
async def scrape_website(ctx: RunContext[None], url: str) -> str:
    """
    Scrape content from a specified webpage.
    Returns the visible text content of the page.
    
    Args:
        url: The URL of the webpage to scrape
        
    Returns:
        The visible text content of the webpage
    """
    print(f"\n🌐 Tool Called: scrape_website(url='{url}')")
    
    try:
        # Run the blocking requests.get in an executor to keep it async
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, requests.get, url)
        
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text content
        text = soup.get_text(separator="\n", strip=True)
        
        # Limit the output to avoid overwhelming the context
        max_chars = 5000
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n\n... (Content truncated, showing first {max_chars} characters)"
        
        print(f"  ✅ Scraped {len(text)} characters from {url}")
        
        return text
    
    except Exception as e:
        error_msg = f"Error scraping website: {str(e)}"
        print(f"  ❌ {error_msg}")
        return error_msg


# Tool 3: Summarize text
@agent.tool
def summarize_search_results(ctx: RunContext[None], search_results: str, focus: str = "general") -> str:
    """
    Create a structured summary of search results focusing on specific aspects.
    
    Args:
        search_results: The raw search results text to summarize
        focus: What aspect to focus on (e.g., "general", "recent", "technical")
        
    Returns:
        A structured summary of the key points
    """
    print(f"\n📝 Tool Called: summarize_search_results(focus='{focus}')")
    
    # This is a simple helper - in practice, you might want more sophisticated processing
    lines = search_results.split('\n')
    summary_lines = []
    
    for line in lines:
        if line.startswith('Title:') or line.startswith('Description:'):
            summary_lines.append(line)
    
    result = f"Summary (focus: {focus}):\n" + "\n".join(summary_lines[:10])
    print(f"  ✅ Created summary with {len(summary_lines)} key points")
    
    return result


# Main function to demonstrate the agent
async def main():
    print("=" * 70)
    print("  Pydantic AI Research Agent with Web Search & Scraping")
    print("=" * 70)
    
    # Example 1: Simple web search
    print("\n\n📌 Example 1: Web Search")
    print("-" * 70)
    query1 = "What are the latest developments in AI agents?"
    print(f"Query: {query1}")
    result1 = await agent.run(query1)
    print(f"\n💬 Agent Response:\n{result1.output}")
    
    # Example 2: Search and scrape
    print("\n\n" + "=" * 70)
    print("📌 Example 2: Search with Follow-up Scraping")
    print("-" * 70)
    query2 = "Search for Python async programming tutorials and get detailed content from the first result"
    print(f"Query: {query2}")
    result2 = await agent.run(query2)
    print(f"\n💬 Agent Response:\n{result2.output}")
    
    # Example 3: Research task with multiple tools
    print("\n\n" + "=" * 70)
    print("📌 Example 3: Multi-step Research")
    print("-" * 70)
    query3 = "Research Pydantic AI framework. Search for information and scrape the official documentation if found."
    print(f"Query: {query3}")
    result3 = await agent.run(query3)
    print(f"\n💬 Agent Response:\n{result3.output}")
    
    # Example 4: Custom query
    print("\n\n" + "=" * 70)
    print("📌 Example 4: Interactive Research")
    print("-" * 70)
    
    # You can uncomment this for interactive mode
    # user_query = input("Enter your research query: ")
    # result = await agent.run(user_query)
    # print(f"\n💬 Agent Response:\n{result.data}")
    
    print("\n\n" + "=" * 70)
    print("  Research Session Complete")
    print("=" * 70)


# Alternative: Create a simple CLI interface
async def interactive_mode():
    """Run the agent in interactive mode"""
    print("=" * 70)
    print("  Interactive Research Assistant")
    print("  Type 'exit' or 'quit' to end the session")
    print("=" * 70)
    
    while True:
        print("\n")
        user_input = input("Your question: ").strip()
        
        if user_input.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!")
            break
        
        if not user_input:
            continue
        
        print("\n🤔 Researching...")
        result = await agent.run(user_input)
        print(f"\n💬 Answer:\n{result.output}")
        print("\n" + "-" * 70)


if __name__ == "__main__":
    # Run the demo examples
    asyncio.run(main())
    
    # Or run in interactive mode (uncomment below)
    # asyncio.run(interactive_mode())