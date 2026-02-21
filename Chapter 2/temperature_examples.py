"""
Chapter 2: Temperature and Top-P Examples
Updated for 2026 with latest models
"""

from openai import OpenAI
import os

# Set up OpenAI API key
# Replace with your actual OpenAI API key or set environment variable
client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
)

# Example for temperature control
def temperature_example():
    """Demonstrates temperature parameter with different models"""
    conversation = [{"role": "user", "content": "What are the specs for the iPhone 12?"}]
    
    # Low temperature with gpt-4o (factual, consistent responses)
    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.3,
        messages=conversation,
    )
    print(f"Low temperature response (gpt-4o):\n{response.choices[0].message.content}\n")

    # High temperature with gpt-5 (more creative, varied responses)
    # Note: gpt-5 only supports temperature=1 (default)
    response = client.chat.completions.create(
        model="gpt-5",
        messages=conversation,
    )
    print(f"High temperature response (gpt-5):\n{response.choices[0].message.content}\n")

# Example for top-p sampling
def top_p_example():
    """Demonstrates top-p (nucleus) sampling parameter"""
    conversation = [{
        "role": "user", 
        "content": "I'm looking for a new pair of wireless headphones for my daily commute. What do you suggest?"
    }]
    
    # Low top-p (more focused, deterministic)
    # Note: gpt-5 uses default parameters
    response = client.chat.completions.create(
        model="gpt-5",
        messages=conversation,
    )
    print(f"Response (gpt-5):\n{response.choices[0].message.content}\n")

    # For comparison, use gpt-4o-mini which supports top_p
    response_mini = client.chat.completions.create(
        model="gpt-4o-mini",
        top_p=0.95,
        messages=conversation,
    )
    print(f"Response with top_p=0.95 (gpt-4o-mini):\n{response_mini.choices[0].message.content}\n")

# Run examples
if __name__ == "__main__":
    print("="*80)
    print("Chapter 2: Temperature and Top-P Examples")
    print("="*80)
    print()
    
    print("--- Temperature Example ---")
    temperature_example()
    
    print("\n--- Top-P Example ---")
    top_p_example()
