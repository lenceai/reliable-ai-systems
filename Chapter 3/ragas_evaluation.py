"""
Chapter 3: RAGAS Evaluation Framework
Updated for 2026 with latest models

REQUIRED INSTALLATION:
pip install ragas datasets
"""

from datasets import load_dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_recall,
    context_precision,
)
import os

def evaluate_rag_system():
    """Evaluate a RAG system using RAGAS framework"""
    
    print("="*80)
    print("RAGAS Evaluation - Automatic RAG Assessment")
    print("="*80)
    print()
    
    # Load evaluation dataset
    print("Loading evaluation dataset...")
    amnesty_qa = load_dataset("explodinggradients/amnesty_qa", "english_v2")
    
    print(f"Dataset loaded: {len(amnesty_qa['eval'])} examples")
    print()
    
    # Run evaluation
    print("Running RAGAS evaluation...")
    print("This may take a few minutes...")
    print()
    
    # RAGAS will automatically use latest OpenAI models
    # It defaults to using gpt-4o-mini for evaluation tasks
    result = evaluate(
        amnesty_qa["eval"],
        metrics=[
            context_precision,
            faithfulness,
            answer_relevancy,
            context_recall,
        ]
    )
    
    # Display results
    print("="*80)
    print("Evaluation Results:")
    print("="*80)
    print()
    print(f"Context Precision: {result['context_precision']:.3f}")
    print(f"Faithfulness:      {result['faithfulness']:.3f}")
    print(f"Answer Relevancy:  {result['answer_relevancy']:.3f}")
    print(f"Context Recall:    {result['context_recall']:.3f}")
    print()
    
    # Convert to DataFrame for detailed view
    df = result.to_pandas()
    print("Detailed Results:")
    print(df.head())
    
    return result

if __name__ == "__main__":
    # Make sure OPENAI_API_KEY is set
    if not os.environ.get("OPENAI_API_KEY"):
        print("⚠️  Warning: OPENAI_API_KEY not set!")
        print("Set it with: export OPENAI_API_KEY='your-key'")
        exit(1)
    
    # Run evaluation
    results = evaluate_rag_system()
    
    print()
    print("="*80)
    print("✅ Evaluation Complete!")
    print("="*80)
