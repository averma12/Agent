"""
Example tools for the meta agent framework.
"""
import time
from typing import Dict, List, Any
from meta_agent import ToolDefinition, ParameterDefinition, register_tool


# Example Tool 1: Calculator
def calculator(operation: str, a: float, b: float) -> Dict[str, Any]:
    """Perform basic arithmetic operations."""
    operations = {
        'add': lambda x, y: x + y,
        'subtract': lambda x, y: x - y,
        'multiply': lambda x, y: x * y,
        'divide': lambda x, y: x / y if y != 0 else 'Error: Division by zero'
    }

    if operation not in operations:
        return {
            "success": False,
            "error": f"Unknown operation: {operation}",
            "valid_operations": list(operations.keys())
        }

    try:
        result = operations[operation](a, b)
        return {
            "success": True,
            "operation": operation,
            "inputs": [a, b],
            "result": result
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


calculator_tool = ToolDefinition(
    name="calculator",
    description="Perform basic arithmetic operations (add, subtract, multiply, divide)",
    parameters={
        "operation": ParameterDefinition(
            type="string",
            description="The operation to perform",
            required=True,
            enum=["add", "subtract", "multiply", "divide"]
        ),
        "a": ParameterDefinition(
            type="number",
            description="First number",
            required=True
        ),
        "b": ParameterDefinition(
            type="number",
            description="Second number",
            required=True
        )
    },
    when_to_use="Use when you need to perform mathematical calculations",
    returns="Dictionary with operation result"
)


# Example Tool 2: Search (mock)
def search(query: str, limit: int = 5) -> Dict[str, Any]:
    """Mock search function."""
    # Simulate search results
    mock_results = [
        {"title": f"Result {i+1} for '{query}'", "score": 0.9 - (i * 0.1)}
        for i in range(min(limit, 5))
    ]

    return {
        "query": query,
        "results_count": len(mock_results),
        "results": mock_results
    }


search_tool = ToolDefinition(
    name="search",
    description="Search for information in a knowledge base",
    parameters={
        "query": ParameterDefinition(
            type="string",
            description="The search query",
            required=True
        ),
        "limit": ParameterDefinition(
            type="integer",
            description="Maximum number of results to return",
            required=False,
            default=5
        )
    },
    when_to_use="Use when you need to find information about a topic",
    returns="Dictionary with search results"
)


# Example Tool 3: Web Scraper (mock)
def web_scraper(url: str) -> Dict[str, Any]:
    """Mock web scraping function."""
    time.sleep(0.5)  # Simulate network delay

    return {
        "url": url,
        "status": "success",
        "content": f"Mock content from {url}",
        "title": f"Page Title for {url}",
        "word_count": 1234
    }


web_scraper_tool = ToolDefinition(
    name="web_scraper",
    description="Fetch and parse content from a web URL",
    parameters={
        "url": ParameterDefinition(
            type="string",
            description="The URL to scrape",
            required=True
        )
    },
    when_to_use="Use when you need to fetch content from a specific website",
    returns="Dictionary with scraped content and metadata"
)


# Example Tool 4: Data Analyzer
def data_analyzer(data: List[float], analysis_type: str = "summary") -> Dict[str, Any]:
    """Analyze numerical data."""
    if not data:
        return {"error": "No data provided"}

    if analysis_type == "summary":
        return {
            "count": len(data),
            "min": min(data),
            "max": max(data),
            "mean": sum(data) / len(data),
            "sum": sum(data)
        }
    elif analysis_type == "detailed":
        sorted_data = sorted(data)
        mid = len(sorted_data) // 2
        median = sorted_data[mid] if len(sorted_data) % 2 else (sorted_data[mid-1] + sorted_data[mid]) / 2

        return {
            "count": len(data),
            "min": min(data),
            "max": max(data),
            "mean": sum(data) / len(data),
            "median": median,
            "sum": sum(data),
            "range": max(data) - min(data)
        }
    else:
        return {"error": f"Unknown analysis type: {analysis_type}"}


data_analyzer_tool = ToolDefinition(
    name="data_analyzer",
    description="Analyze numerical data and compute statistics",
    parameters={
        "data": ParameterDefinition(
            type="array",
            description="List of numbers to analyze",
            required=True
        ),
        "analysis_type": ParameterDefinition(
            type="string",
            description="Type of analysis to perform",
            required=False,
            default="summary",
            enum=["summary", "detailed"]
        )
    },
    when_to_use="Use when you need to compute statistics on numerical data",
    returns="Dictionary with statistical analysis results"
)


# Register all tools
def register_example_tools():
    """Register all example tools to the global registry."""
    register_tool(calculator_tool, calculator)
    register_tool(search_tool, search)
    register_tool(web_scraper_tool, web_scraper)
    register_tool(data_analyzer_tool, data_analyzer)


if __name__ == "__main__":
    # Test tools individually
    print("Testing Calculator:")
    print(calculator("add", 5, 3))
    print(calculator("multiply", 4, 7))

    print("\nTesting Search:")
    print(search("machine learning", limit=3))

    print("\nTesting Web Scraper:")
    print(web_scraper("https://example.com"))

    print("\nTesting Data Analyzer:")
    print(data_analyzer([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "detailed"))
