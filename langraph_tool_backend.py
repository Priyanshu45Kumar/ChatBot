
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
import requests
import os

API_KEY = os.getenv("STOCK_API_KEY")
search_engine = DuckDuckGoSearchRun(region="us-en")

@tool
def web_search(query: str) -> str:
    """Search the internet for current information."""

    try:
        return search_engine.invoke(query)

    except Exception as e:
        return f"Web search is temporarily unavailable: {str(e)}"

@tool
def calculator(first_num:float,second_num:float,operation:str)->dict:
    """
    Perform a basic arithmetic operation on two numbers.
    supported operations: add,sub,mul,div 
    """

    try:
        if operation == 'add':
            result = first_num+second_num
        elif operation == 'sub':
            result = first_num-second_num
        elif operation == 'mul':
            result =  first_num*second_num 
        elif operation == 'div':
            if second_num == 0:
                return {"error":"Division by Zero is not allowed"}
            result = first_num/second_num
        else:
            print( "operation are  not valid")               
        return {"first_num":first_num, "second_num":second_num,'operation':operation,'result':result} 
    except Exception as e:
        return {"error":str(e)}


@tool
def get_stock_price(symbol:str)->dict:
    """
    fetch latest stock price for a given symbol
    """  
    url= f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={API_KEY}"
    r = requests.get(url)
    return r.json()

tools = [web_search,get_stock_price,calculator]


 
