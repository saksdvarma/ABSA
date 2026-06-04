from datasets import load_dataset
import sys
import io

# Ensure UTF-8 output
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def check_samples():
    try:
        # Load the default configuration
        dataset = load_dataset("Multilingual-NLP/M-ABSA")
        print(f"Splits: {dataset.keys()}")
        train_set = dataset['train']
        print(f"Total train samples: {len(train_set)}")
        
        # Check samples from different parts of the dataset
        indices = [0, 1000, 5000, 10000, 20000]
        for i in indices:
            if i < len(train_set):
                print(f"\nIndex {i}:")
                print(f"{repr(train_set[i]['text'])[:500]}...")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_samples()
