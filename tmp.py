import requests
from bs4 import BeautifulSoup

# Step 1: Fetch the webpage
url = "https://www.python.org/"
response = requests.get(url)

# Step 2: Parse the HTML
soup = BeautifulSoup(response.text, "html.parser")

# Step 3: Extract all visible text
text = soup.get_text(separator="\n", strip=True)

print(text)
