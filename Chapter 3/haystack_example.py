"""
Chapter 3: Haystack RAG Pipeline Example
Updated for 2026 with latest models

REQUIRED INSTALLATION:
pip install haystack-ai
"""

# Note: This requires haystack-ai package
# pip install haystack-ai

from haystack import Pipeline
from haystack.components.generators import OpenAIGenerator
from haystack.components.builders import PromptBuilder

def create_rag_pipeline():
    """Creates a simple RAG pipeline with Haystack"""
    
    # Create a simple prompt template
    template = """
    Given the following context, answer the question.
    
    Context: {{ context }}
    
    Question: {{ question }}
    
    Answer:
    """
    
    # Initialize pipeline
    pipeline = Pipeline()
    
    # Add components
    pipeline.add_component("prompt_builder", PromptBuilder(template=template))
    pipeline.add_component("llm", OpenAIGenerator(model="gpt-4o-mini"))  # Updated to gpt-4o-mini
    
    # Connect components
    pipeline.connect("prompt_builder", "llm")
    
    return pipeline

def run_example():
    """Run a simple example with the pipeline"""
    pipeline = create_rag_pipeline()
    
    # Example context and question
    context = """
    Python is a high-level, interpreted programming language. 
    It was created by Guido van Rossum and first released in 1991.
    Python emphasizes code readability with significant whitespace.
    """
    
    question = "Who created Python?"
    
    # Run the pipeline
    result = pipeline.run({
        "prompt_builder": {
            "context": context,
            "question": question
        }
    })
    
    print(f"Question: {question}")
    print(f"Answer: {result['llm']['replies'][0]}")
    
    return result

if __name__ == "__main__":
    print("="*80)
    print("Chapter 3: Haystack RAG Pipeline with gpt-4o-mini")
    print("="*80)
    print()
    
    run_example()
