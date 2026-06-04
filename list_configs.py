from datasets import get_dataset_config_names

def list_configs():
    try:
        configs = get_dataset_config_names("Multilingual-NLP/M-ABSA")
        print(f"Configs: {configs}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    list_configs()
