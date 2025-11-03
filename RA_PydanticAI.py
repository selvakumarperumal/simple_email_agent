from pydantic_ai.models.google import GoogleModel
from pydantic_ai import Agent, RunContext
from pydantic_ai.providers.google import GoogleProvider
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
import asyncio
from pydantic import BaseModel
from datetime import datetime
import random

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

# Define response models
class WeatherData(BaseModel):
    temperature: float
    conditions: str
    humidity: int
    wind_speed: float

class CityInfo(BaseModel):
    city: str
    country: str
    population: int
    timezone: str

# Create the agent
agent = Agent(
    model=google_model,
    system_prompt=(
        "You are a helpful assistant that can provide weather information, "
        "city details, and perform calculations. Always be friendly and informative."
    )
)

# Tool 1: Get weather information
@agent.tool
async def get_weather(ctx: RunContext[None], city: str) -> WeatherData:
    """
    Get current weather information for a given city.
    
    Args:
        city: Name of the city to get weather for
    """
    print(f"  🔧 Tool Called: get_weather(city='{city}')")
    # Simulate API call with mock data
    await asyncio.sleep(0.5)
    
    weather_conditions = ["Sunny", "Cloudy", "Rainy", "Partly Cloudy", "Clear"]
    
    result = WeatherData(
        temperature=round(random.uniform(15, 35), 1),
        conditions=random.choice(weather_conditions),
        humidity=random.randint(40, 90),
        wind_speed=round(random.uniform(5, 25), 1)
    )
    print(f"  ✅ Returned: {result}")
    return result

# Tool 2: Get city information
@agent.tool
async def get_city_info(ctx: RunContext[None], city: str) -> CityInfo:
    """
    Get detailed information about a city.
    
    Args:
        city: Name of the city to get information about
    """
    print(f"  🔧 Tool Called: get_city_info(city='{city}')")
    # Mock city database
    city_data = {
        "london": CityInfo(city="London", country="UK", population=9000000, timezone="GMT"),
        "new york": CityInfo(city="New York", country="USA", population=8800000, timezone="EST"),
        "tokyo": CityInfo(city="Tokyo", country="Japan", population=14000000, timezone="JST"),
        "paris": CityInfo(city="Paris", country="France", population=2200000, timezone="CET"),
        "sydney": CityInfo(city="Sydney", country="Australia", population=5300000, timezone="AEDT"),
    }
    
    await asyncio.sleep(0.3)
    
    city_lower = city.lower()
    if city_lower in city_data:
        result = city_data[city_lower]
    else:
        # Default for unknown cities
        result = CityInfo(
            city=city,
            country="Unknown",
            population=1000000,
            timezone="UTC"
        )
    
    print(f"  ✅ Returned: {result}")
    return result

# Tool 3: Calculate temperature conversion
@agent.tool
def convert_temperature(
    ctx: RunContext[None], 
    temperature: float, 
    from_unit: str, 
    to_unit: str
) -> dict:
    """
    Convert temperature between Celsius, Fahrenheit, and Kelvin.
    
    Args:
        temperature: Temperature value to convert
        from_unit: Source unit (celsius, fahrenheit, kelvin)
        to_unit: Target unit (celsius, fahrenheit, kelvin)
    """
    print(f"  🔧 Tool Called: convert_temperature(temp={temperature}, from={from_unit}, to={to_unit})")
    from_unit = from_unit.lower()
    to_unit = to_unit.lower()
    
    # Convert to Celsius first
    if from_unit == "celsius":
        celsius = temperature
    elif from_unit == "fahrenheit":
        celsius = (temperature - 32) * 5/9
    elif from_unit == "kelvin":
        celsius = temperature - 273.15
    else:
        return {"error": "Invalid source unit"}
    
    # Convert from Celsius to target
    if to_unit == "celsius":
        result = celsius
    elif to_unit == "fahrenheit":
        result = (celsius * 9/5) + 32
    elif to_unit == "kelvin":
        result = celsius + 273.15
    else:
        return {"error": "Invalid target unit"}
    
    output = {
        "original": temperature,
        "from_unit": from_unit,
        "converted": round(result, 2),
        "to_unit": to_unit
    }
    print(f"  ✅ Returned: {output}")
    return output

# Tool 4: Get current time
@agent.tool
def get_current_time(ctx: RunContext[None]) -> str:
    """
    Get the current date and time.
    """
    print(f"  🔧 Tool Called: get_current_time()")
    result = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"  ✅ Returned: {result}")
    return result


# Main function to run the agent
async def main():
    print("=== Pydantic AI Agent Demo ===\n")
    
    # Example 1: Get weather
    print("Example 1: Getting weather information")
    result1 = await agent.run("What's the weather like in London?")
    print(f"Response: {result1.output}\n")
    
    # Example 2: Get city info
    print("Example 2: Getting city information")
    result2 = await agent.run("Tell me about Tokyo")
    print(f"Response: {result2.output}\n")
    
    # Example 3: Temperature conversion
    print("Example 3: Converting temperature")
    result3 = await agent.run("Convert 25 degrees Celsius to Fahrenheit")
    print(f"Response: {result3.output}\n")
    
    # Example 4: Multiple tools
    print("Example 4: Using multiple tools")
    result4 = await agent.run(
        "What's the weather in Paris and what's the current time?"
    )
    print(f"Response: {result4.output}\n")
    
    # Example 5: Interactive mode (optional)
    print("Example 5: Interactive query")
    result5 = await agent.run(
        "Give me weather for Sydney, city population, and convert 30°C to Kelvin"
    )
    print(f"Response: {result5.output}\n")


if __name__ == "__main__":
    asyncio.run(main())