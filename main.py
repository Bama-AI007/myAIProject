import os
from dotenv import load_dotenv
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()

def main():
    print("Hello from myaiproject!")
    
    # 1. Define your raw input data
    information = """
Elon Reeve Musk is a businessman and former public official
who is the CEO and largest shareholder of Tesla and SpaceX. 
Musk has been the wealthiest person in the world since 2025, 
and became the first and only trillionaire in terms of US dollars in 2026. 
as of June 2026, Forbes estimates his net worth to be US$1.2 trillion.
Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated in 1989 
to Canada. he has Canadian citizenship since his mother was born there. 
He received bachelor's degrees in 1997 
from the University of Pennsylvania before moving to California to pursue business ventures. 
In 1995, 
Musk co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal,
 which was acquired by eBay in 2002. Musk also became an American citizen in 2002.
In 2002, Musk founded and became CEO and chief engineer of SpaceX, a space technology company.
 the company has since led innovations in reusable rockets and commercial spaceflight. 
 Musk joined Tesla as an early investor in 2004 and became its CEO and product architect in 2008.
   it has since become a leader in electric vehicles. In 2015, Musk co-founded OpenAI to advance artificial intelligence (AI) 
    """
    
    # 2. Define the template
    summary_template = """
Given the information {information} about a person I want you to create:
 1. A short summary
 2. Two facts about them
"""

    # 3. Create the prompt template
    prompt_template = PromptTemplate(
        input_variables=["information"], 
        template=summary_template
    )

    # 4. Initialize the model
    llm = ChatOllama(temperature=0, model="gemma4:31b-cloud")
    
    # 5. Build and invoke the LCEL chain
    chain = prompt_template | llm
    response = chain.invoke(input={"information": information})
    
    # 6. Print the AI response text
    print("\n--- AI Response ---")
    print(response.content)

if __name__ == "__main__":
    main()