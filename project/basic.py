from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts.prompt import PromptTemplate
from langchain.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

if __name__ == "__main__":
    # Define the prompt to ask for top music players in a country
    summary_prompt = """
    Please provide a list of the top music players (artists, bands, etc.) from the country mentioned.
    Example: If the country is "India", you should return names of popular Indian music artists.
    {country}
    """
    
    # Create a prompt template
    prompt_template = PromptTemplate(input_variables=["country"], template=summary_prompt)

    # Initialize the language model with the API key
    llm = ChatGoogleGenerativeAI(
        model='gemini-1.5-flash',
        api_key=os.getenv('GOOGLE_API_KEY')
    )

    # Combine the prompt template with the language model and the output parser
    chain = prompt_template | llm | StrOutputParser()

    # Invoke the chain with the country name as input
    country_input = {"country": "India"}
    res = chain.invoke(country_input)
    
    # Print the result (top music players in India)
    print("Top music players in India:", res)
