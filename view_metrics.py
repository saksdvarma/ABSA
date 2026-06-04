import json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def main():
    with open("hybrid_metrics.json", "r") as f:
        metrics = json.load(f)
    print("Metrics currently saved in hybrid_metrics.json:", metrics)

if __name__ == "__main__":
    main()
