import ollama

llama_model_path = "C:/models/Meta-Llama-3-8B-Instruct.Q4_0.gguf"  # Update this to your model path

def run_llama_inference(input_data):
    # Load the model
    model = ollama.create(model="llama", model_path=llama_model_path)  # Ensure the correct function signature is used.

    
    # Perform inference
    result = model.chat(input_data)
    return result
