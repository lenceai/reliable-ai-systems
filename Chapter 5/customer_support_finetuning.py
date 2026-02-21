"""
Chapter 5: Customer Support Fine-tuning Project
Updated for 2026 with latest fine-tuning practices
"""

from openai import OpenAI
import json
import os

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def prepare_training_data():
    """Prepare customer support training data for fine-tuning"""
    
    training_examples = [
        {
            "messages": [
                {"role": "system", "content": "You are a helpful customer support agent for TechCorp."},
                {"role": "user", "content": "How do I reset my password?"},
                {"role": "assistant", "content": "To reset your password, go to the login page and click 'Forgot Password'. Enter your email address and we'll send you a reset link within 5 minutes."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a helpful customer support agent for TechCorp."},
                {"role": "user", "content": "What's your return policy?"},
                {"role": "assistant", "content": "We offer a 30-day return policy for all products. Items must be unused and in original packaging. Contact support@techcorp.com to initiate a return."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a helpful customer support agent for TechCorp."},
                {"role": "user", "content": "My order hasn't arrived yet"},
                {"role": "assistant", "content": "I'd be happy to help track your order. Could you please provide your order number? It should be in your confirmation email and starts with TC-."}
            ]
        },
        # Add more examples for real fine-tuning (need 10+ examples minimum)
    ]
    
    # Save to JSONL format
    with open('training_data.jsonl', 'w') as f:
        for example in training_examples:
            f.write(json.dumps(example) + '\n')
    
    print(f"✅ Created training file with {len(training_examples)} examples")
    return 'training_data.jsonl'

def upload_training_file(filename):
    """Upload training file to OpenAI"""
    
    print(f"Uploading {filename}...")
    with open(filename, 'rb') as f:
        response = client.files.create(
            file=f,
            purpose='fine-tune'
        )
    
    print(f"✅ File uploaded: {response.id}")
    return response.id

def create_fine_tuning_job(file_id):
    """Create fine-tuning job with gpt-4o-mini-2024-07-18"""
    
    # Use gpt-4o-mini for fine-tuning (cost-effective, good performance)
    print("Creating fine-tuning job with gpt-4o-mini-2024-07-18...")
    
    job = client.fine_tuning.jobs.create(
        training_file=file_id,
        model="gpt-4o-mini-2024-07-18",  # Latest fine-tunable model
        hyperparameters={
            "n_epochs": 3  # Adjust based on your data
        }
    )
    
    print(f"✅ Fine-tuning job created: {job.id}")
    print(f"Status: {job.status}")
    return job.id

def check_job_status(job_id):
    """Check fine-tuning job status"""
    
    job = client.fine_tuning.jobs.retrieve(job_id)
    
    print(f"Job ID: {job.id}")
    print(f"Status: {job.status}")
    print(f"Model: {job.model}")
    
    if job.fine_tuned_model:
        print(f"✅ Fine-tuned model ready: {job.fine_tuned_model}")
    
    return job

def test_fine_tuned_model(model_name):
    """Test the fine-tuned model"""
    
    print(f"\nTesting fine-tuned model: {model_name}")
    
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a helpful customer support agent for TechCorp."},
            {"role": "user", "content": "How long does shipping take?"}
        ]
    )
    
    print(f"Response: {response.choices[0].message.content}")
    return response

if __name__ == "__main__":
    print("="*80)
    print("Chapter 5: Customer Support Fine-tuning")
    print("Using gpt-4o-mini-2024-07-18 for fine-tuning")
    print("="*80)
    print()
    
    # Step 1: Prepare training data
    print("Step 1: Preparing training data...")
    training_file = prepare_training_data()
    print()
    
    # Step 2: Upload file (uncomment to run)
    # print("Step 2: Uploading training file...")
    # file_id = upload_training_file(training_file)
    # print()
    
    # Step 3: Create fine-tuning job (uncomment to run)
    # print("Step 3: Creating fine-tuning job...")
    # job_id = create_fine_tuning_job(file_id)
    # print()
    
    # Step 4: Check status (run later after job starts)
    # job = check_job_status(job_id)
    
    # Step 5: Test fine-tuned model (after job completes)
    # test_fine_tuned_model(job.fine_tuned_model)
    
    print("✅ Training data prepared!")
    print("\nTo continue:")
    print("1. Uncomment the upload and fine-tuning steps above")
    print("2. Wait for job to complete (check status periodically)")
    print("3. Test your fine-tuned model")
